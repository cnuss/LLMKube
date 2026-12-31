#!/usr/bin/env bash
#
# Builds what spec.executor vz runs inside the VM, from internal/vz/guest:
#
#   hack/build-llmkube-vm-guest.sh kernel <output file>
#       The guest kernel: apple/containerization's arm64 config at
#       containerization_version below, plus gpu.fragment
#       (CONFIG_DRM_VIRTIO_GPU) and balloon.fragment (CONFIG_VIRTIO_BALLOON).
#       It builds in a linux/arm64 Debian container,
#       natively on Apple silicon or an arm64 Linux runner.
#   hack/build-llmkube-vm-guest.sh image <OCI layout dir> [<image reference>]
#       The mtlv llamacpp image (enginecontainer.LlamaCppMtlvImage unless a
#       reference is given): llama.cpp at LLAMA_CPP_BASE_COMMIT with
#       llama.cpp-mtlv.patch and the mtlv library, as a linux/arm64 OCI layout
#       llmkube-metal-agent vm --oci-layout loads.
#   hack/build-llmkube-vm-guest.sh apir-host <output dir>
#       The host half of llama.cpp's API Remoting for upstream llama.cpp
#       images: libggml-base, libggml-metal and libggml-virtgpu-backend,
#       darwin/arm64 dylibs at enginecontainer.LlamaCppRevision with
#       internal/vz/guest/apir/*.patch, which the
#       Metal GPU device loads. Runs on macOS with cmake and Xcode's command
#       line tools.
#   hack/build-llmkube-vm-guest.sh apir-guest <output dir>
#       The guest half: libggml-virtgpu.so at the same revision with
#       internal/vz/guest/apir/*.patch, built with GGML_BACKEND_DL as upstream's
#       images are, and the libdrm.so.2 it needs, in a linux/arm64 Ubuntu
#       24.04 container (the images' base).
#
#   hack/build-llmkube-vm-guest.sh apir-build-record
#       Prints the llama-cpp-build.json both halves write, the build they come
#       from; make vm-payload refuses halves whose records differ from it.
#
# Needs docker with buildx (image, apir-guest) and network access to GitHub,
# kernel.org and Docker Hub.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
guest="$repo_root/internal/vz/guest"
containerization_version=0.54.0

usage() {
  echo "usage: $0 kernel <output file> | image <OCI layout dir> [<image reference>] |" \
    "apir-host <output dir> | apir-guest <output dir> | apir-build-record" >&2
  exit 2
}

# go_constant prints a string constant of pkg/enginecontainer.
go_constant() {
  local value
  value="$(sed -n "s/^const $1 = \"\(.*\)\"$/\1/p" "$repo_root/pkg/enginecontainer/llamacpp_build.go")"
  [[ -n "$value" ]] || { echo "could not read $1 from pkg/enginecontainer/llamacpp_build.go" >&2; exit 1; }
  echo "$value"
}

# fetch_llama_cpp checks llama.cpp out at revision into dir.
fetch_llama_cpp() {
  local dir="$1" revision="$2"
  git init -q "$dir"
  git -C "$dir" remote add origin https://github.com/ggml-org/llama.cpp
  git -C "$dir" fetch -q --depth 1 origin "$revision"
  git -C "$dir" checkout -q FETCH_HEAD
}

# print_build_record prints llama-cpp-build.json.
print_build_record() {
  printf '{"version":"%s","revision":"%s"}\n' "$(go_constant LlamaCppBuild)" "$(go_constant LlamaCppRevision)"
}

# apply_apir_patches applies internal/vz/guest/apir/*.patch to the llama.cpp
# checkout in dir: both halves build from the same patched tree.
apply_apir_patches() {
  local patch
  for patch in "$guest"/apir/*.patch; do
    git -C "$1" apply "$patch"
  done
}

# write_build_record writes llama-cpp-build.json into dir.
write_build_record() {
  print_build_record > "$1/llama-cpp-build.json"
}

# Flags both API Remoting halves share: only ggml, no llama.cpp tools.
apir_cmake_flags=(
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_VIRTGPU=ON
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
)

build_apir_host() {
  local output="$1"
  [[ "$(uname -s)/$(uname -m)" == Darwin/arm64 ]] || { echo "apir-host builds on Apple silicon macOS" >&2; exit 1; }
  local work
  work="$(mktemp -d "${TMPDIR:-/tmp}/llmkube-vm-apir-host.XXXXXX")"
  trap 'rm -rf "$work"' RETURN
  fetch_llama_cpp "$work/llama.cpp" "$(go_constant LlamaCppRevision)"
  apply_apir_patches "$work/llama.cpp"
  # libggml-metal and libggml-virtgpu-backend find libggml-base beside
  # them; GGML_VIRTGPU_BACKEND=ONLY skips the guest half, which needs libdrm.
  cmake -S "$work/llama.cpp" -B "$work/build" "${apir_cmake_flags[@]}" \
    -DGGML_METAL=ON -DGGML_BLAS=OFF -DGGML_VIRTGPU_BACKEND=ONLY \
    -DCMAKE_INSTALL_RPATH=@loader_path -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 >/dev/null
  cmake --build "$work/build" --parallel "$(sysctl -n hw.ncpu)" --target ggml-metal ggml-virtgpu-backend >/dev/null
  rm -rf "$output"
  mkdir -p "$output"
  for library in libggml-base.0.dylib libggml-metal.0.dylib libggml-virtgpu-backend.0.dylib; do
    cp -L "$work/build/bin/$library" "$output/$library"
  done
  write_build_record "$output"
  echo "built the API Remoting host libraries into $output"
}

build_apir_guest() {
  local output="$1"
  local work out_dir
  work="$(mktemp -d "${TMPDIR:-/tmp}/llmkube-vm-apir-guest.XXXXXX")"
  trap 'rm -rf "$work"' RETURN
  fetch_llama_cpp "$work/llama.cpp" "$(go_constant LlamaCppRevision)"
  apply_apir_patches "$work/llama.cpp"
  rm -rf "$output"
  mkdir -p "$output"
  out_dir="$(cd "$output" && pwd)"
  # $ORIGIN, so libggml-virtgpu.so finds the libdrm beside it in any image;
  # libggml-base is the image's own, already loaded by llama-server.
  docker run --rm --platform linux/arm64 -v "$work/llama.cpp:/src:ro" -v "$out_dir:/out" \
    docker.io/library/ubuntu:24.04 bash -euo pipefail -c "
      apt-get update >/dev/null
      DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        cmake make g++ pkg-config libdrm-dev ca-certificates >/dev/null
      cp -R /src /tmp/llama.cpp
      cmake -S /tmp/llama.cpp -B /tmp/build ${apir_cmake_flags[*]} \
        -DGGML_BACKEND_DL=ON -DGGML_CPU=OFF '-DCMAKE_INSTALL_RPATH=\$ORIGIN' >/dev/null
      cmake --build /tmp/build --parallel \$(nproc) --target ggml-virtgpu >/dev/null
      cp /tmp/build/bin/libggml-virtgpu.so /out/
      cp -L /usr/lib/aarch64-linux-gnu/libdrm.so.2 /out/libdrm.so.2
    "
  write_build_record "$output"
  echo "built the API Remoting guest backend into $output"
}

build_kernel() {
  local output="$1"
  local out_dir
  mkdir -p "$(dirname "$output")"
  out_dir="$(cd "$(dirname "$output")" && pwd)"
  docker run --rm --platform linux/arm64 \
    -v "$guest/kernel:/kernel:ro" -v "$out_dir:/out" \
    docker.io/library/debian:trixie bash -euo pipefail -c "
      apt-get update >/dev/null
      apt-get install -y --no-install-recommends build-essential bc bison flex libssl-dev libelf-dev \
        curl ca-certificates xz-utils python3 cpio >/dev/null
      curl -fsSLo /tmp/config-arm64 \
        https://raw.githubusercontent.com/apple/containerization/$containerization_version/kernel/config-arm64
      WORK=/tmp/kbuild /kernel/build-gpu-kernel.sh /tmp/config-arm64 /tmp/kernel-out gpu /kernel/gpu.fragment \
        /kernel/balloon.fragment
      cp /tmp/kernel-out/vmlinux-arm64-gpu '/out/$(basename "$output")'
    "
  echo "built $output"
}

build_image() {
  local layout="$1" reference="${2:-}"
  if [[ -z "$reference" ]]; then
    reference="$(sed -n 's/^const LlamaCppMtlvImage = "\(.*\)"$/\1/p' "$repo_root/pkg/enginecontainer/container.go")"
  fi
  [[ -n "$reference" ]] || { echo "could not read LlamaCppMtlvImage from pkg/enginecontainer/container.go" >&2; exit 1; }
  local context
  context="$(mktemp -d "${TMPDIR:-/tmp}/llmkube-vm-image.XXXXXX")"
  trap 'rm -rf "$context"' RETURN
  git init -q "$context/llama.cpp"
  git -C "$context/llama.cpp" remote add origin https://github.com/ggml-org/llama.cpp
  git -C "$context/llama.cpp" fetch -q --depth 1 origin "$(cat "$guest/LLAMA_CPP_BASE_COMMIT")"
  git -C "$context/llama.cpp" checkout -q FETCH_HEAD
  git -C "$context/llama.cpp" apply "$guest/llama.cpp-mtlv.patch"
  rm -rf "$context/llama.cpp/.git"
  cp -R "$guest/mtlv" "$context/mtlv"
  cp "$guest/image/Dockerfile" "$context/Dockerfile"
  rm -rf "$layout"
  mkdir -p "$layout"
  docker buildx build --platform linux/arm64 --tag "$reference" \
    --output "type=oci,tar=false,dest=$layout" "$context"
  echo "built $reference into $layout"
}

case "${1:-}" in
  kernel) [[ $# -eq 2 ]] || usage; build_kernel "$2" ;;
  image) [[ $# -eq 2 || $# -eq 3 ]] || usage; build_image "$2" "${3:-}" ;;
  apir-host) [[ $# -eq 2 ]] || usage; build_apir_host "$2" ;;
  apir-guest) [[ $# -eq 2 ]] || usage; build_apir_guest "$2" ;;
  apir-build-record) [[ $# -eq 1 ]] || usage; print_build_record ;;
  *) usage ;;
esac
