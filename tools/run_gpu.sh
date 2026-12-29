#!/usr/bin/env bash
# Builds everything, runs every test on this machine's GPU, benchmarks it and draws the figures.
# Usage: tools/run_gpu.sh [largest batch, default 65536]
# WITH_CUPQC=1 downloads NVIDIA's cuPQC SDK (159 MB, under NVIDIA's own licence) and adds it to the
# comparison. CUPQC_DIR=/path/to/sdk uses a copy you already have.
# The downloaded CUDA 13 compiler needs driver 580 or newer.
set -euo pipefail
cd "$(dirname "$0")/.."
max_batch=${1:-65536}
out="results/$(date +%Y%m%d_%H%M)"
tools=$PWD/.tools

nvidia-smi >/dev/null || { echo "nvidia-smi failed: no NVIDIA GPU is visible here"; exit 1; }

# Get what is missing from PyPI, inside this folder, without root.
need=()
command -v cmake >/dev/null || need+=(cmake)
command -v ninja >/dev/null || need+=(ninja)
command -v nvcc >/dev/null || need+=("nvidia-cuda-nvcc==13.5.*" "nvidia-cuda-crt==13.5.*" "nvidia-nvvm==13.5.*"
                                     "nvidia-cuda-runtime==13.5.*")
python3 -c "import matplotlib" 2>/dev/null || need+=(matplotlib)
export PYTHONPATH="$tools${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$PATH:$tools/bin:$tools/nvidia/cu13/bin"
if [ ${#need[@]} -gt 0 ] && [ ! -e "$tools/.done" ]; then
  echo "== installing ${need[*]} into .tools"
  python3 -m pip install --quiet --upgrade --target "$tools" "${need[@]}"
  # The pip packages leave these libraries where nvcc and nvlink don't look.
  if [ -d "$tools/nvidia/cu13" ]; then
    ln -sfn lib "$tools/nvidia/cu13/lib64"
    ln -sfn ../lib "$tools/nvidia/cu13/nvvm/lib64"
    ln -sf libnvvm.so.4 "$tools/nvidia/cu13/lib/libnvvm.so"
  fi
  touch "$tools/.done"
fi

mkdir -p "$out"
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv | tee "$out/gpu.csv"
nvcc --version | tail -2 | tee "$out/nvcc.txt"
grep -m1 'model name' /proc/cpuinfo > "$out/cpu.txt" || true

echo "== build (the GPU kernels take a few minutes)"
cmake -G Ninja -B build-gpu -S . -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-native}" ${CMAKE_ARGS:-} >"$out/configure.txt"
cmake --build build-gpu
[ -x build-gpu/test_gpu ] || { echo "CMake found no working CUDA compiler, see $out/configure.txt"; exit 1; }

if [ -n "${WITH_CUPQC:-}" ] && [ -z "${CUPQC_DIR:-}" ]; then
  sdk=cupqc-sdk-0.6.1-x86_64
  [ -d "$tools/$sdk" ] || { mkdir -p "$tools" && curl -fL --progress-bar \
    "https://developer.download.nvidia.com/compute/cupqc/redist/cupqc/$sdk.tar.gz" | tar -xz -C "$tools"; }
  CUPQC_DIR=$tools/$sdk
fi
if [ -n "${CUPQC_DIR:-}" ]; then
  echo "== build the cuPQC comparison (its library needs CUDA 13.3 or newer)"
  arch=${CUDA_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')}
  nvcc -std=c++17 -O3 -dlto -arch="sm_$arch" --expt-relaxed-constexpr -Iinclude -I"$CUPQC_DIR/include" \
    -I"$CUPQC_DIR/include/cupqc" -L"$CUPQC_DIR/lib" bench/bench_cupqc.cu src/gpu_buffer.cu -lcupqc-pk \
    -o build-gpu/bench_cupqc || echo "cuPQC did not build, carrying on without it"
fi

echo "== tests"
ctest --test-dir build-gpu --output-on-failure | tee "$out/tests.txt" || echo "SOME TESTS FAILED, see $out/tests.txt"
build-gpu/test_gpu tests/vectors/kat.txt | tee "$out/test_gpu.txt"
build-gpu/key_exchange

echo "== benchmarks"
build-gpu/bench_cpu >"$out/cpu.csv" 2>"$out/cpu_stages.csv"
build-gpu/bench_gpu "$max_batch" >"$out/gpu_bench.csv" 2>"$out/gpu_stages.csv"
if [ -x build-gpu/bench_cupqc ]; then build-gpu/bench_cupqc "$max_batch" >"$out/cupqc.csv"; fi
python3 bench/report.py "$out"
echo "done: $out"
