/*
Copyright 2026.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package enginecontainer

// LlamaCppBuild is the upstream llama.cpp build every default llama.cpp image
// comes from: the controller's CPU default, its NVIDIA image and router
// mode, and the metal-agent's spec.executor vz default, whose Metal GPU path
// the agent builds from this same build (hack/build-llmkube-vm-guest.sh reads
// both constants here). One build means a service accepts the same flags
// whether or not its Model declares a GPU, and an immutable tag means two
// rollouts of the same service run the same server (#2214). Upstream does
// not publish images for every build, so a bump picks a build that has both
// server-<build> and server-cuda-<build> on GHCR. b11854 has both (checked
// 2026-10-24), and it served chat on a GB10 on CPU and CUDA.
const LlamaCppBuild = "b11854"

// LlamaCppRevision is LlamaCppBuild's commit, which upstream's images carry
// in their org.opencontainers.image.revision label.
const LlamaCppRevision = "8e5a58df87ab59dfceb5b961ae26691e39f30c24"

// LlamaCppImage is upstream's server image of LlamaCppBuild.
const LlamaCppImage = "ghcr.io/ggml-org/llama.cpp:server-" + LlamaCppBuild
