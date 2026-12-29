# mlkem-gpu

ML-KEM (FIPS 203) in C++, then CUDA. ML-KEM is the NIST key-exchange standard designed to hold up
against quantum computers. The goal is a GPU version that is easy to read and measured honestly
against NVIDIA cuPQC on the same card.

**This is a learning project. Don't use it to protect real data.**

## Status

| Part | State |
|---|---|
| Python reference | passes all 240 NIST ACVP cases in `tests/vectors` |
| C++ NTT | in progress, see [docs/01-ntt.md](docs/01-ntt.md) |
| C++ ML-KEM on the CPU | not started |
| CUDA version | not started |
| Benchmarks against cuPQC and a CPU library | not started |

## Build and test

Needs a C++20 compiler, CMake 3.20 and Python 3.10. On Windows, use WSL2.

```bash
cmake -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

Add `-DMLKEM_SANITIZE=ON` to the first command to catch overflows and out-of-range indexing.

The four JSON files in `tests/vectors` come from NIST's
[ACVP-Server](https://github.com/usnistgov/ACVP-Server) repository. `ntt.txt` is made by
`tests/make_ntt_vectors.py`.
