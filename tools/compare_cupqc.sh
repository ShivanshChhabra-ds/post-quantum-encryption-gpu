#!/usr/bin/env bash
# Times this library against cuPQC at each of cuPQC's block sizes, so that it is compared at its best.
# Run WITH_CUPQC=1 tools/run_gpu.sh first: this reuses its compiler, its build and the SDK.
set -euo pipefail
cd "$(dirname "$0")/.."
tools=$PWD/.tools
export PATH="$PATH:$tools/bin:$tools/nvidia/cu13/bin" PYTHONPATH="$tools${PYTHONPATH:+:$PYTHONPATH}"
sdk=${CUPQC_DIR:-$tools/cupqc-sdk-0.6.1-x86_64}
[ -x build-gpu/bench_gpu ] && [ -d "$sdk" ] || { echo "run WITH_CUPQC=1 tools/run_gpu.sh first"; exit 1; }
out="results/$(date +%Y%m%d_%H%M)_cupqc"
mkdir -p "$out"
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv >"$out/gpu.csv"
arch=${CUDA_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')}
echo "== build (a minute or two)"
nvcc -std=c++17 -O3 -dlto -arch="sm_$arch" --expt-relaxed-constexpr -Iinclude -I"$sdk/include" \
  -I"$sdk/include/cupqc" -L"$sdk/lib" bench/bench_cupqc.cu src/gpu_buffer.cu -lcupqc-pk -o build-gpu/bench_cupqc
echo "== benchmarks"
build-gpu/bench_gpu >"$out/gpu_bench.csv" 2>"$out/gpu_stages.csv"
build-gpu/bench_cupqc >"$out/cupqc.csv"
python3 bench/report.py "$out"
echo "done: $out"
