---
title: The vz Executor on Metal
description: Run a Metal InferenceService's engine container in a Linux VM with the Mac's GPU attached, the way a kubelet runs a Pod.
---

# The vz Executor on Metal

> **Experimental.** The agent runs VM services only when it is started with
> `--enable-experimental-vz`.

By default the [Metal agent](/docs/guides/macos-metal) runs each engine as a
native process on the Mac. With `spec.executor: vz` it runs the engine's
container image in a Linux VM instead, with the Mac's Metal GPU attached
through a virtio-gpu device. The VM runs the same image, command, args and env
the operator would put in the service's Pod. The engine gets the model file's
directory read-only and no network interface.

Each VM is a child of the agent: `llmkube-metal-agent vm`, the agent's own
binary. The agent carries the VM's Linux kernel and init and llama.cpp's
API Remoting libraries inside it. It extracts the kernel and the host
libraries to `<state-dir>/bin` the first time a VM service starts. There is
nothing else to install.

## Requirements

The native executor stays the default; `executor: vz` is opt-in per service
and per Mac.

- An Apple silicon Mac on macOS 27 or later, where Virtualization.framework
  is supported.
- A darwin/arm64 release of the Metal agent, which carries the VM's kernel,
  init and API Remoting libraries and is signed with the
  `com.apple.security.virtualization` and
  `com.apple.security.cs.disable-library-validation` entitlements (see
  [The Metal GPU](#the-metal-gpu)).
- The agent started with `--enable-experimental-vz`. Without it, VM services
  are refused with `ExecutorNotAvailable`, and the agent loads neither
  Virtualization.framework nor Security.framework, so it runs as before on
  any macOS and any build.
- A Model with `hardware.accelerator: metal`. The operator refuses
  `executor: vz` on any other Model, at admission and at reconcile.
- llama.cpp as the service's runtime. Other runtimes have no VM image and
  are refused with `ExecutorNotAvailable`.

### The preflight

With `--enable-experimental-vz` the agent checks, when it starts, that the Mac
and its own binary can run a VM:

| Check | Passes when |
|-------|-------------|
| `platform` | the agent is the darwin/arm64 build |
| `macOS version` | `sysctl kern.osproductversion` is 27 or later (the Metal GPU device is a `VZCustomVirtioDevice`) |
| `Virtualization.framework` | `+[VZVirtualMachine isSupported]` is true |
| `virtualization entitlement` | the running agent binary is signed with `com.apple.security.virtualization` |
| `VM payload` | the binary carries the guest kernel, the guest init and both API Remoting halves |

Off darwin/arm64 only the platform check runs. When any check fails the agent
logs one warning, `vz executor unavailable: the vz preflight failed`, whose
`failedChecks` names each failed check, and does not offer vz. It keeps
serving native engines. A service with `executor: vz` is refused with
`ExecutorNotAvailable`, and its status message carries the same checks:

```text
spec.executor vz is unavailable on this host: the metal-agent's vz preflight
failed: macOS version: 26.6.1, not 27 or later (the Metal GPU device is a
VZCustomVirtioDevice)
```

Run the same checks yourself with the agent binary; it prints each failed
check and exits 1, or prints `vz preflight passed`:

```bash
llmkube-metal-agent vz-preflight
```

`llmkube metal join` runs it before it uses the join string when the agent
gets `--enable-experimental-vz` (`--agent-arg enable-experimental-vz`, or
the flag kept from the LaunchAgent or config file of an earlier join), and
refuses the join with the failed checks. An agent binary older than the
preflight has no `vz-preflight`; join says so and goes on.

The agent runs the preflight once, at start. VMs a previous agent started
are adopted from their records whatever its result: they keep serving
until their spec changes or they stop, and the next start of such a
service is refused while the preflight fails.

## Run a service in a VM

```yaml
apiVersion: inference.llmkube.dev/v1alpha1
kind: InferenceService
metadata:
  name: qwen3-8b
spec:
  modelRef: qwen3-8b
  runtime: llamacpp
  executor: vz
  contextSize: 8192
  resources:
    cpu: "4"
    memory: 4Gi
```

- `spec.image` defaults to upstream's llama.cpp server image, unmodified, at
  the build the operator pins for every llama.cpp default
  (`ghcr.io/ggml-org/llama.cpp:server-b11854`).
- `spec.resources.cpu` and `spec.resources.memory` size the VM. Unset, it gets
  4 CPUs and 4 GiB.
- Without `spec.contextSize` the engine gets `--ctx-size 2048`, as a native
  engine does, and memory admission charges the KV cache for that context.
  A `--ctx-size` or `-c` in `spec.extraArgs` is the one the engine runs.
- `spec.env` entries need a literal `value`; `valueFrom` cannot be resolved
  outside the cluster.
- The model is shared read-only into the VM at `/models`. A single file is
  shared from the directory holding it; a Model with `spec.files` is shared
  from its staged directory, so split shards, the `spec.mmproj` projector and
  subdirectories are all in the VM, and the engine is handed `files[0]` and
  the projector at their paths under `/models`.
- The engine listens on a unix socket inside the VM. The agent relays it to
  the engine's loopback port, so the relay, health checks and the client proxy
  work as they do for a native engine.

## The Metal GPU

An upstream llama.cpp image reaches the GPU through llama.cpp's own
[API Remoting](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/VirtGPU.md)
backend, ggml-virtgpu. The image stays as published:

- In the guest, the agent adds `libggml-virtgpu.so` (and the `libdrm.so.2`
  it needs) under `/.llmkube/gpu` in the VM's root filesystem, and sets
  `GGML_BACKEND_PATH` and `GGML_REMOTING_USE_APIR_CAPSET=1` in the engine's
  environment. llama-server loads it beside its CPU backends, and
  `--n-gpu-layers` puts the layers on it.
- On the host, the VM's virtio-gpu device answers the backend's commands by
  calling `libggml-virtgpu-backend`, which runs them on llama.cpp's own Metal
  backend, `libggml-metal`. No virglrenderer is involved.

The agent builds both halves with patches of its own. The guest's
`libggml-virtgpu.so` carries
`internal/vz/guest/apir/ggml-virtgpu-get-alloc-size.patch`. Unpatched at b11854,
the backend reserves only a graph tensor's own size, while ggml-metal's flash
attention writes per-workgroup results past it. For a prompt whose first
batch is under 20 tokens that overwrote other tensors, and the answer came
out wrong. The patched backend asks the host for every tensor's size. The
host library carries one too,
`internal/vz/guest/apir/ggml-virtgpu-backend-free-dispatch-contexts.patch`:
unpatched, it kept the ggml context it decodes each graph and tensor into,
about 1.6 MB per graph for a 9B model, so the VM process grew with every
token. The image is unchanged.

The two halves share ggml's op numbering and tensor layout, so they have to
come from one llama.cpp build. The agent carries the pair for the pinned
build and reads an upstream image's build from its
`org.opencontainers.image.revision` label. An upstream llama.cpp image of
another build is refused with `ExecutorNotAvailable`, and the message names the
image's build and the one this agent supports. An image without llama.cpp's
`org.opencontainers.image.source` label gets nothing added and brings its own
GPU backend: LLMKube's Linux Metal (mtlv) image,
`ghcr.io/defilantech/llmkube-llama-mtlv:b1b770d`, is one, set with
`spec.image`.

The guest maps every llama.cpp buffer, weights included, through the GPU
device's shared-memory window, which is 8 GiB. VZ backs the window with a
PCI BAR, and a larger window has come out longer than its BAR on macOS
27.3, after which Linux drops it and the engine has no GPU. An upstream llama.cpp
image's service whose model weights and KV cache together (the agent's
memory estimate) pass 8 GiB is refused before it starts with
`ExecutorNotAvailable`, and the message names both sizes. The mtlv image keeps
its weights in GPU-only buffers outside the window, so the window does not
bound it. The VM's log names the window's size.

The host libraries are the agent's own payload, signed ad hoc by the linker.
They are extracted by sha256 into the agent's private state directory and
checked before every start. The hardened runtime's library validation
accepts only libraries signed by the agent's own team, so the agent carries
`com.apple.security.cs.disable-library-validation`. Release and
`make build-metal-agent-vm` builds sign it in from `internal/vz/vz.entitlements`.

One GPU context per VM: llama.cpp's host library keeps its Metal backend in
process globals and cannot load twice. That fits one engine per VM. An
engine that restarts inside its VM gets no GPU until the VM restarts.

## Memory

Memory admission charges a VM service its guest memory plus the estimate it
charges a native engine: the weights and KV cache live in GPU memory on the
host either way. An 8B model at Q4 is about 3 GB of guest memory and 5.5 GB on
the host.

The image's root filesystem is unpacked into guest memory on every boot,
where a Pod's image would stay on disk, so the VM gets its size on top of
`spec.resources.memory`. Upstream's llama.cpp image at b11854 takes about
800 MiB (most of it ffmpeg), and the mtlv image about 150 MiB. Memory
admission charges it too: the size of the root filesystem a VM on this Mac
last booted for the same image reference, or 1 GiB for an image no VM here
has resolved yet. Admission does not pull an image to size it. Nothing written inside the VM
survives a restart.

The guest holds what llama.cpp keeps on the CPU: the token embeddings (its
input layer), the CPU compute buffers, and llama-server's prompt cache and
context checkpoints. llama-server's defaults fill up to 8 GiB of prompt
cache (`--cache-ram 8192`) and keep up to 32 context checkpoints per slot
(`--ctx-checkpoints 32`), both grown request by request until the guest's
OOM killer stops the engine. A checkpoint copies a hybrid model's recurrent
state (Qwen3.5) or a sliding-window model's SWA cache (Gemma 3): the
`attention.sliding_window` tokens of every KV layer, at the service's KV cache
type. For a chat service the agent sizes both to the guest instead. It takes
`spec.resources.memory`, less the token embeddings read from the model's GGUF
header, 512 MiB for the compute buffers and 512 MiB for the guest kernel and
the engine's heap. The checkpoints get at most half of what is left, and the
prompt cache the rest. A model whose checkpoints the header cannot size gets
`--ctx-checkpoints 0`; llama-server makes none for a plain attention model
anyway, and an architecture whose window llama.cpp sets in code rather than
in the file (Gemma 2 without the key, Llama 4) loses its checkpoints. A model
that keeps more than its token
embeddings on the CPU (fewer `--n-gpu-layers` than its layers plus one,
`--cpu-moe`, `--override-tensor`, `--no-kv-offload`), and a file whose
header the agent cannot read, get `--cache-ram 0` and
`--ctx-checkpoints 0`. Raise `spec.resources.memory` for a bigger cache. A
`--cache-ram` or `--ctx-checkpoints` in `spec.extraArgs`, or its
`LLAMA_ARG_CACHE_RAM` or `LLAMA_ARG_CTX_CHECKPOINTS` in `spec.env`, is kept,
and the checkpoints it sets come out of the cache's share. Embedding and
rerank services keep the `--cache-ram 0` their mode sets.

### The guest's own view

Every 5 seconds the guest's init reports its kernel's MemTotal, MemAvailable
and Shmem (tmpfs, the root filesystem among it) and the engine's resident
memory. The VM records the latest report in its state directory, and the
agent reads it:

- `llmkube_metal_agent_vm_guest_memory_total_bytes`,
  `llmkube_metal_agent_vm_guest_memory_available_bytes` and
  `llmkube_metal_agent_vm_guest_engine_rss_bytes`, labelled with the
  service's name and namespace.
- The `VMGuestMemoryPressure` condition on the InferenceService: True with
  reason `GuestMemoryLow` while MemAvailable is under 10% of MemTotal or
  under 256 MiB, False with `GuestMemoryNormal` otherwise.
- A `VMGuestMemoryLow` Warning event when the guest turns low, at most every
  10 minutes while it stays low. It names the engine's memory and what to
  change before the guest kernel's OOM killer stops the engine: raise
  `spec.resources.memory`, or lower `spec.contextSize` or `--cache-ram`.

The watchdog's numbers are the host's cost of the VM; these are the guest's.

### The memory balloon

A VM's guest memory costs the host only as the guest touches it, and a page
the guest frees is not handed back on its own: a model load that fills the
guest's page cache would keep that memory on the host for the VM's life.
Each VM has a virtio memory balloon (`VZVirtioTraditionalMemoryBalloonDevice`;
the guest kernel has `CONFIG_VIRTIO_BALLOON`). VZ offers no free page
reporting, so the VM process steers the balloon from the guest's memory
reports. Each report carries what the balloon actually holds
(`nr_balloon_pages`), and the policy works from MemAvailable: with
deflate-on-OOM negotiated, the guest's MemTotal still counts the balloon's
pages. The VM's log shows the negotiated features at boot
(`llmkube-init: memory balloon features …`).

- The guest keeps a margin available: 512 MiB or an eighth of the VM's
  memory, whichever is larger.
- Memory goes back to the host only from an idle engine: one that used at
  most 2% of a CPU over the last 30 seconds (each report carries the
  engine's CPU time; llama-server burns CPU on every token it serves). Pages
  an engine touches while it serves stay touched, so taking memory under
  load would reclaim nothing and leave the guest short.
- It goes a 256 MiB step at a time, only while the guest has the margin, a
  step and 64 MiB more available, at most every 20 seconds and never in the
  first 20, after the guest compacts its memory. Each step waits until a
  report shows the balloon took in the last one.
- Memory comes back to the guest at once, all of it, when MemAvailable falls
  under the margin or the guest's use rises by 256 MiB or more between two
  reports. The guest's kernel also deflates the balloon on its own before
  its OOM killer acts.
- After a give-back the balloon takes nothing for 5 minutes, twice as long
  for each give-back within an hour of the last, up to an hour.
- The target stays between VZ's `minimumAllowedMemorySize` and the VM's
  memory. The VM's log names every target it sets, and
  `llmkube_metal_agent_vm_guest_balloon_bytes` what the balloon holds.

## Startup

The first start of an image pulls it into `<state-dir>/vm/images`. The VM
itself is up in under a second, and a cached model answers its first health
check a few seconds later. Under launchd the first model load then
takes about 20 seconds while the host compiles llama.cpp's Metal shaders,
well inside the agent's `--llama-server-startup-timeout` (120 seconds by
default).

## Limits

- One GPU tenant per VM: each VM service gets its own VM and its own GPU
  device.
- Runtime `llamacpp` only for now. Another runtime with `executor: vz` is
  refused with `ExecutorNotAvailable` until it has a VM image.
- The engine's log is `llmkube-vm-<namespace>-<name>.log` in the model store,
  beside the native engines' logs.

The VM's GPU device is a Go port of
[metal-virtio](https://github.com/defilantech/metal-virtio) (Apache-2.0); its
notice is in `internal/vz/NOTICE`.
