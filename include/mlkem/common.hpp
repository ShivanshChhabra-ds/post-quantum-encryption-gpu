// Shared definitions. Everything in include/mlkem compiles for the CPU and for CUDA from the same
// source, so the code that passes NIST's tests on the CPU is the code that runs on the GPU.
#pragma once
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define MLKEM_HD __host__ __device__ __forceinline__
#else
#define MLKEM_HD inline
#endif

// Full unrolling keeps the Keccak state in registers on the GPU: once every index is a constant, the
// compiler can split the 25-lane array into separate variables.
#if defined(__CUDACC__)
#define MLKEM_UNROLL _Pragma("unroll")
#elif defined(__clang__)
#define MLKEM_UNROLL _Pragma("clang loop unroll(full)")
#elif defined(__GNUC__)
#define MLKEM_UNROLL _Pragma("GCC unroll 32")
#else
#define MLKEM_UNROLL
#endif

// Marks bytes that are derived from a secret but are published anyway, such as rho. It does nothing
// except in tests/test_constant_time.cpp, which defines it to tell Valgrind.
#ifndef MLKEM_DECLASSIFY
#define MLKEM_DECLASSIFY(ptr, len) ((void)0)
#endif

namespace mlkem {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

inline constexpr int kN = 256;
inline constexpr u32 kQ = 3329;

// Returns x, but hides from the optimiser what is known about it. Without this, Clang 18 at -O3 turns
// the last step of decapsulation into a branch on a secret. See docs/writeup.md.
MLKEM_HD u64 hide(u64 x) {
#if !defined(__CUDA_ARCH__) && (defined(__GNUC__) || defined(__clang__))
  __asm__("" : "+r"(x));
#endif
  return x;
}

// Every ML-KEM input and output is a multiple of 32 bytes, so all of them are handled as arrays of
// 64-bit words. This assumes a little-endian machine, which covers x86, ARM and NVIDIA GPUs.
struct ConstView {  // word i of one item, `stride` words apart in memory
  const u64* p;
  std::size_t stride = 1;
  MLKEM_HD u64 load(std::size_t i) const { return p[i * stride]; }
  MLKEM_HD ConstView at(std::size_t i) const { return {p + i * stride, stride}; }
};

struct View {
  u64* p;
  std::size_t stride = 1;
  MLKEM_HD u64 load(std::size_t i) const { return p[i * stride]; }
  MLKEM_HD void store(std::size_t i, u64 w) const { p[i * stride] = w; }
  MLKEM_HD View at(std::size_t i) const { return {p + i * stride, stride}; }
};

template <int K_, int Eta1, int Eta2, int Du, int Dv>
struct Params {
  static constexpr int K = K_, eta1 = Eta1, eta2 = Eta2, du = Du, dv = Dv;
  // Sizes in 64-bit words.
  static constexpr int poly_words = 48;  // 256 coefficients of 12 bits
  static constexpr int ek_words = K * poly_words + 4;
  static constexpr int dk_words = 2 * K * poly_words + 12;
  static constexpr int ct_words = 4 * (Du * K + Dv);
  static constexpr int ss_words = 4;
  // Sizes in bytes.
  static constexpr int ek_bytes = 8 * ek_words, dk_bytes = 8 * dk_words, ct_bytes = 8 * ct_words;
};

using MlKem512 = Params<2, 3, 2, 10, 4>;
using MlKem768 = Params<3, 2, 2, 10, 4>;
using MlKem1024 = Params<4, 2, 2, 11, 5>;

}  // namespace mlkem
