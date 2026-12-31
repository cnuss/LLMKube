---
title: Memory-pressure protection
description: How the LLMKube Metal agent keeps a Mac from running out of memory. It checks each model against a memory budget before it starts, a watchdog reports pressure on every InferenceService and evicts only when LLMKube is the cause, and it restarts an engine that outgrows its memory charge.
---

# Memory-pressure protection

A Mac serving models has no Kubernetes memory accounting: llama-server runs
as a native process, outside any pod limit. Without protection, an oversized
model or a runaway warmup can swap-thrash the whole machine and take
unrelated programs down with it. The Metal agent guards against that in
three places:

1. **Before a start**, a pre-flight check charges each model's weights, KV
   cache and overhead against a memory budget and refuses a model that does
   not fit.
2. **While models run**, a watchdog samples host memory, reports a
   `MemoryPressure` condition on every InferenceService it manages, and,
   when you opt in, evicts the lowest-priority one before the kernel does.
3. **For each engine**, the same watchdog holds the engine's measured memory
   to a limit derived from what admission charged it, and restarts an engine
   that stays above it.

The recording below shows three llama.cpp services on a kind cluster, one
with `evictionProtection: true`. The watchdog reaches Critical, reports the
condition on every service, and holds fire.

<AsciinemaCast
  src="/casts/memory-pressure.cast"
  title="Real-time recording on a kind cluster, idle waits compressed."
/>

## Before a start: the memory budget

The agent estimates a model's memory cost (weights, KV cache and overhead)
before it starts `llama-server`. A model that does not fit in what the
running models have left is refused: the InferenceService gets
`status.schedulingStatus: InsufficientMemory` and one Warning Event, and the
agent re-checks it on a backoff of up to a minute, so it starts once memory
frees up.

The budget is a fraction of the Mac's memory: 67% on a Mac with 36 GB or
less, and 75% above that, changed with the agent flag `--memory-fraction`. When
the agent cannot size a model at all, it fails closed with
`MemoryCheckFailed` instead of starting it blind, because Metal wires model
memory so the kernel cannot page it out. `--memory-check-mode warn` restores
the old log-and-start behavior.

How the KV cache is sized, the budget table, and what `InsufficientMemory`
covers are in [Memory budgets](/docs/guides/macos-metal#memory-budgets) in the
macOS guide.

## An engine that is already serving

`InsufficientMemory` also covers an engine that is already running. When the
agent starts, it adopts the engines a previous agent process left running, and
after it starts it re-estimates each adopted engine's charge with the current
estimate. If that charge does not fit, the InferenceService gets the same
status and one Warning Event for the report, with a message that starts
`engine is serving over its memory budget:` (an agent before #2597 wrote
`adopted engine is serving over its memory budget:`; both wordings are
recognized). Nothing is stopped: the engine keeps serving, the re-estimated
bytes are charged against the budget so a model started later must fit next to
them, and the agent re-checks the report on its 30-second refit pass as
well as on the refusal backoff, clearing `status.schedulingStatus` and
`status.schedulingMessage` once the charge fits
again: after another model is stopped and its charge released, or after the
Model's `spec.hardware.memoryBudget` or `spec.hardware.memoryFraction` is
raised high enough for the charge to fit, up to this host's limit. The charge
can miss the Model's own budget, or the shared host budget it competes for with
the other engines: when the message says the budget is already committed to
other services, those are the siblings holding it. With that prefix in
`status.schedulingMessage`, free memory or raise the budget, unless the message
says the budget is `clamped to this host's`: the Model's budget already reaches
the limit then, so raise the limit itself with `--memory-fraction` or
`--allow-model-memory-budget-override`; without the prefix, the model was
refused and starts on its own once it fits.

A budget edit reaches a serving engine without a restart: every 30 seconds the
agent re-fits the engines it serves against the budgets their Models set today,
so lowering a Model's `spec.hardware.memoryBudget` or
`spec.hardware.memoryFraction` below a serving engine's charge is reported with
the same status and one Warning Event, whether the engine was spawned by this
agent or adopted from a previous one. Nothing is stopped, restarted or reloaded
for a report, and the same report also appears when the shared host budget is
simply fuller, even though no Model was edited. The status clears once the
charge fits again, after the budget is raised back or memory is freed
elsewhere.

## While models run: the watchdog

Every `--memory-watchdog-interval` (10 seconds by default; `0` turns it off)
the watchdog samples host memory and each managed process's memory
footprint. On macOS that is the process's phys_footprint, the number Activity
Monitor shows, which counts the GPU memory a Metal engine allocates and RSS
leaves out; on Linux it is the process's resident set size (RSS):

- **Pressure level.** When available memory falls below
  `--memory-pressure-warning` (default `0.20` of total) the level is Warning;
  below `--memory-pressure-critical` (default `0.10`) it is Critical. The
  level is the `llmkube_metal_agent_memory_pressure_level` gauge.
- **Visibility on the workload.** Every managed InferenceService gets a
  `MemoryPressure` status condition, including services that opted out of
  eviction, and an Event on each change of level, so `kubectl describe isvc`
  shows it without Prometheus.
- **Friendly-fire guard.** Even at Critical, the watchdog does not evict
  unless LLMKube's processes hold more than 50% of the system's memory. If
  something else is eating the memory, stopping a model would not fix it.
  The refusal is counted in
  `llmkube_metal_agent_evictions_skipped_total{reason="below_guard"}`, so
  you can alert on "the Mac is in distress, but not because of us".

### Which service is evicted

Eviction is off by default. With `--eviction-enabled`, at Critical and past
the guard, the watchdog picks a target by these rules, in order:

1. **Safety floor.** With one managed process or none, nothing is evicted:
   a single-tenant Mac should not be emptied by its own watchdog.
2. **Only engines the agent owns.** Every engine whose process the agent
   started or adopted is a candidate: llama-server, natively or under
   `spec.executor: vz`, a MetalRuntime binary or image, mlx-server,
   vllm-swift and TensorFold. A model in a shared daemon is not: oMLX,
   Ollama and a MetalRuntime with `spec.daemon` keep running when one of
   their models is stopped, so stopping it this way frees no memory the
   watchdog can count on.
3. **Opt-outs.** Services with `spec.evictionProtection: true` are skipped.
4. **Lowest `spec.priority`.** The same scale used for GPU scheduling, from
   lowest to highest: `batch`, `low`, `normal`, `high`, `critical`.
5. **Ties.** The largest footprint, then the oldest start.

Before the engine stops, its EndpointSlice endpoint is marked not ready, so
callers stop being routed to it at once rather than after the stop's grace
period; once it has stopped, the agent removes its Service and EndpointSlice
as it does for a scale to zero.

An evicted service stays stopped, so the controller cannot start it again
into the same pressure. The agent starts it again only when all of these
hold:

- Pressure has been Normal for 2 minutes without a break. A Warning or
  Critical sample starts the 2 minutes over.
- Available memory, less the larger of the engine's footprint when it was
  evicted and its memory charge, stays at or above the Warning threshold
  (`--memory-pressure-warning`, 20% of total by default). The band between
  that and the Critical threshold is the margin that keeps a service
  evicted at Critical from coming straight back to it.
- Its charge fits this host's memory budget next to the engines running.
- Its restart backoff has passed. The first restart after an eviction does
  not wait; a service evicted again less than 10 minutes after it came back
  waits 1 minute, then 2, 4 and so on up to 30 minutes, and a service that
  stays up for 10 minutes starts from no wait again.

## Priority at admission: preemption

Eviction acts on measured pressure. Admission acts on charges: a start that
does not fit the memory budget next to the engines already running is
refused with `InsufficientMemory`, whatever their priority. With
`--memory-preemption-enabled` (off by default, like eviction, because it
stops running engines), such a start stops lower-priority engines on the
same agent instead, when that makes it fit, after Kubernetes pod
preemption:

- Only an engine of strictly lower `spec.priority` than the starting
  service is stopped, never one of equal or higher priority, never one with
  `spec.evictionProtection: true`, and never a model in a shared daemon
  (oMLX, Ollama, a daemon MetalRuntime).
- Engines are taken lowest priority first, then largest charge, until the
  start fits; then every one the start still fits without is kept.
- When stopping every candidate would not make the start fit, nothing is
  stopped and the start is refused as before.
- A stopped service gets `status.schedulingStatus: PreemptedForMemory` and
  a Warning Event naming the service that preempted it. Its endpoint is
  withdrawn before its engine stops.
- It restarts like an evicted service, on the rules above, once its charge
  fits this host's budget again. Its restart is an admission like any other:
  it can preempt only engines of lower priority than its own, so it never
  preempts the service that stopped it.

Only a start preempts, whether a first start, a restart after a crash or a
spec change. The 30-second serving-budget refit and the re-estimate of an
adopted engine report a charge that does not fit and stop nothing.

Preemption needs the watchdog (`--memory-watchdog-interval` above 0), whose
Normal samples restart the services it stops; the agent refuses to start
with `--memory-preemption-enabled` and no watchdog.

## Turn on eviction

These are flags on the agent on the Mac, not Helm values. Give them to
`llmkube metal join` with `--agent-arg`:

```bash
llmkube metal join llmkube://... \
  --agent-arg eviction-enabled=true \
  --agent-arg memory-preemption-enabled=true \
  --agent-arg memory-pressure-critical=0.10 \
  --agent-arg memory-pressure-warning=0.20
```

On a Mac that is already joined, add them to the agent's LaunchAgent plist
and reload it, as in
[Changing the agent's flags](/docs/guides/macos-metal#changing-the-agents-flags).
A later `join` keeps them.

Mark a service that must never be evicted:

```yaml
apiVersion: inference.llmkube.dev/v1alpha1
kind: InferenceService
metadata:
  name: chat-prod
spec:
  modelRef: qwen3-8b
  priority: critical
  evictionProtection: true
```

Adding `evictionProtection` or changing `priority` on a running service
takes effect without restarting its engine: the agent picks the edit up on
its next poll of the InferenceService (every 5 seconds), and the watchdog
ticks after that use it.

## Each engine's memory limit

Eviction reacts to the host running short; it does not notice one engine
growing past what it was admitted with while the host still has room, a leak
in the engine or in a vz engine's `vm` process for instance. The engine
memory limit does. On every watchdog sample the agent compares each engine's
measured footprint, the per-engine number above (for a vz engine, its `vm`
process plus the VirtualMachine service holding the guest's memory), with
its limit:

```
limit = max(factor × charge, charge + 512 MiB)
```

`charge` is the memory admission charged the engine when it started; the
factor is `--engine-memory-limit-factor` (default `1.5`). An engine above its
limit on every sample for `--engine-memory-limit-window` (default `2m`) is
stopped and started again through the same path as a health restart: its
endpoint is withdrawn first, and restarts that keep coming back off from 10
seconds to 5 minutes. The agent emits a Warning Event with reason
`EngineMemoryLimitExceeded` that names the footprint, the limit, the factor
and the charge, and counts the restart in
`llmkube_metal_agent_engine_memory_limit_restarts_total`. One sample at or
under the limit starts the window again.

The defaults:

- **Factor 1.5.** The charge already counts the weights, the KV cache at the
  configured context and the engine's overhead. Half as much again is past
  what an estimate misses; it is memory the engine was never sized for.
- **Window 2 minutes**, twelve samples at the default 10-second watchdog
  interval. It outlasts a load or a long prompt's brief peak, and lets a leak
  add only two minutes' worth before the restart.
- **At least 512 MiB over the charge.** A small engine's footprint is mostly
  fixed overhead (the Metal driver, the runtime) that does not scale with its
  model, so 1.5 times a 200 MiB charge would restart it for normal use.

It applies to every engine whose process the agent runs: llama-server,
mlx-server, vllm-swift, TensorFold, MetalRuntime engines and vz engines,
and a `spec.executor: podman` engine, measured by its container. It skips a
model in a shared daemon (oMLX, Ollama, a MetalRuntime with `spec.daemon`),
whose footprint is not one model's. An engine with no charge (admitted with `--memory-check-mode=warn` after a
failed estimate) is not limited, and the agent logs that once. An engine
adopted after an agent restart is limited from its first reconcile, once its
charge has been re-estimated from its InferenceService and Model.

Set `--engine-memory-limit-window 0` to turn it off, and give either flag to
`llmkube metal join` with `--agent-arg`. A service can change its factor or
opt out:

```yaml
spec:
  engineMemoryLimit:
    factor: 2      # this service's limit is twice its charge
    # disabled: true  # or: never restart it for its footprint
```

Like `evictionProtection`, an edit takes effect without restarting the
engine.

**How it relates to the rest.** Eviction is host-wide, opt-in, picks the
lowest-priority llama-server and keeps it stopped until there is room again;
the engine limit is per engine, on by default, and restarts the engine that
grew. Under vz, the guest kernel enforces the guest's RAM on its own and
OOM-kills inside the VM; the engine limit covers the host side, the `vm`
process and what it maps, which the guest cannot see.

## Metrics worth alerting on

The agent serves these on `127.0.0.1:9090/metrics` on the Mac. The
[metrics reference](/docs/reference/metrics) lists the rest.

| Metric | Type | Meaning |
| --- | --- | --- |
| `llmkube_metal_agent_memory_pressure_level` | gauge | 0 Normal, 1 Warning, 2 Critical. Page on Critical: host memory is under stress. |
| `llmkube_metal_agent_evictions_total` | counter | Services stopped by the watchdog. A non-zero rate means it is pruning under pressure. |
| `llmkube_metal_agent_engine_memory_limit_restarts_total{name,namespace}` | counter | Engines restarted for staying above their memory limit. A service that keeps showing up here is leaking or under-charged. |
| `llmkube_metal_agent_memory_preemptions_total` | counter | Engines stopped so a higher-priority start fits the memory budget (`--memory-preemption-enabled`). |
| `llmkube_metal_agent_evictions_skipped_total{reason}` | counter | Why an eviction did not happen: `disabled`, `below_guard`, `empty`, `floor`, `all_protected` or `runtime_ineligible`. |
| `llmkube_metal_agent_process_rss_bytes` | gauge | Memory footprint per managed process (phys_footprint on macOS, RSS on Linux), for capacity planning and spotting the model that is growing. |
