# Post-quantum encryption on NVIDIA GPUs (ML-KEM)

ML-KEM for NVIDIA GPUs, in C++ and CUDA. ML-KEM ([FIPS 203](https://nvlpubs.nist.gov/nistpubs/fips/nist.fips.203.pdf))
is the NIST standard for agreeing on a secret key in a way that a quantum computer shouldn't be able to
break. This code runs a whole batch of key exchanges at once, one per GPU thread.

The CPU and GPU versions are compiled from the same headers, so the functions that pass NIST's tests on
the CPU are the ones the GPU runs. [docs/writeup.md](docs/writeup.md) explains the design and a timing
leak that the compiler added by itself.

**Research code. Don't use it to protect real data.** It hasn't been audited, and nothing here protects
against another program sharing the GPU.

## What has been checked

| Check | Result |
|---|---|
| 240 NIST ACVP cases, all three parameter sets, on the CPU | pass |
| The same 240 cases on an independent Python version | pass |
| Same seeds give the same bytes as liboqs | pass |
| No branch or memory index depends on a secret (Valgrind, GCC 13 and Clang 18, -O1 to -O3) | pass |
| Address and undefined-behaviour sanitizers | pass |
| GPU build compiles for sm_80, sm_89 and sm_90 | yes |
| 180 NIST cases in both memory layouts, and random batches against the CPU, on an RTX 4050 Laptop GPU | pass |
| No secret-dependent branches in the GPU machine code | **not checked** |

## Speed

ML-KEM-768 on an RTX 4050 Laptop GPU, in operations per second, 65,536 at a time:

| | keygen | encaps | decaps |
|---|---|---|---|
| This code, data already on the GPU | 3.31 M | 2.88 M | 2.16 M |
| NVIDIA cuPQC 0.6.1 at its fastest block size, data already on the GPU | 1.86 M | 1.47 M | 1.29 M |
| This code, including PCIe copies | 1.55 M | 1.80 M | 1.31 M |

![throughput](docs/rtx4050/block_sizes/throughput.png)

That makes this code 1.7 to 2.0 times as fast as cuPQC at this batch size. cuPQC was tried with 32, 64,
128 and 256 threads per operation, and 32 won here. The lead is only for large batches: at 1,024 items
cuPQC is ahead, and for a single key generation it takes 0.11 ms against 0.55 ms.

It's one laptop, and its speed drifts. An [earlier run](docs/rtx4050/report.md) on the same day was
faster for both libraries (4.57 M key generations per second here, 2.05 M for cuPQC at its default of 128
threads). The two programs ran one after the other in each run. Everything measured in the later run is in
[docs/rtx4050/block_sizes](docs/rtx4050/block_sizes/report.md), and `tools/compare_cupqc.sh` repeats it.

## Run it

On a machine with an NVIDIA GPU (Linux, or WSL2 on Windows):

```bash
tools/run_gpu.sh                 # build, test, benchmark, draw the figures
WITH_CUPQC=1 tools/run_gpu.sh    # also compare with NVIDIA's cuPQC library
```

You need a C++17 compiler, Python 3.10 with pip, and driver 580 or newer. The script fetches CMake and the
CUDA compiler into `.tools` if you don't have them. Results land in `results/<date>/report.md`.

Without a GPU you still get the CPU version and its tests:

```bash
cmake -B build && cmake --build build && ctest --test-dir build --output-on-failure
```

If CMake finds [liboqs](https://github.com/open-quantum-safe/liboqs), `bench_cpu` times that too.

## Use it

```cpp
#include "mlkem/gpu.hpp"
using namespace mlkem;

gpu::keygen(ParamSet::k768, gpu::Layout::packed, n, d, z, ek, dk);  // d, z: 32 random bytes per item
gpu::encaps(ParamSet::k768, gpu::Layout::packed, n, ek, m, ct, secret);  // m: 32 random bytes per item
gpu::decaps(ParamSet::k768, gpu::Layout::packed, n, dk, ct, secret);
```

All pointers are device memory. You supply the randomness, and it has to come from a cryptographic
generator. `examples/key_exchange.cu` is a complete program. Before using a key that came from someone
else, call `check_ek`; the batch functions don't.

## Layout

| Path | What's in it |
|---|---|
| `include/mlkem/` | the algorithm: `keccak.hpp`, `ntt.hpp`, `encode.hpp`, `kem.hpp`, and the batch interfaces |
| `src/gpu.cu` | the CUDA kernels |
| `reference/mlkem_ref.py` | plain Python version, for reading beside the standard |
| `tests/`, `bench/`, `examples/` | |
| `docs/rtx4050/` | measurements |
| `tools/run_gpu.sh`, `jobs/run_gpu.pbs` | one-command run, and the same for a PBS cluster |

The four JSON files in `tests/vectors` come from NIST's
[ACVP-Server](https://github.com/usnistgov/ACVP-Server).
