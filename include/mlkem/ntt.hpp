// Arithmetic in Z_q[x]/(x^256 + 1) and the number theoretic transform (FIPS 203, section 4.3).
#pragma once
#include "mlkem/common.hpp"

namespace mlkem {

struct Poly {
  u16 c[kN];
};

// Sums of coefficient products, reduced only once at the end.
struct Accumulator {
  u32 c[kN];
};

MLKEM_HD u32 mulhi(u32 a, u32 b) {
#if defined(__CUDA_ARCH__)
  return __umulhi(a, b);
#else
  return u32((u64(a) * b) >> 32);
#endif
}

// x - q if x >= q, else x, for x < 2q. There is no branch, because x may be secret.
MLKEM_HD u32 subtract_q_once(u32 x) {
  x -= kQ;
  return x + (kQ & (0u - (x >> 31)));
}

// Barrett reduction, valid for every 32-bit x. The estimate floor(x * floor(2^32/q) / 2^32) is at most
// one below the true quotient, so one conditional subtraction finishes the job.
MLKEM_HD u32 reduce(u32 x) {
  constexpr u32 m = u32((u64(1) << 32) / kQ);
  return subtract_q_once(x - mulhi(x, m) * kQ);
}

namespace detail {
constexpr u32 pow17(u32 e) {
  u32 r = 1;
  for (; e != 0; --e) r = r * 17 % kQ;
  return r;
}
constexpr u32 bitrev7(u32 i) {
  u32 r = 0;
  for (int b = 0; b < 7; ++b) r |= ((i >> b) & 1) << (6 - b);
  return r;
}
struct Table {
  u16 v[128];
};
constexpr Table make_zetas() {
  Table t{};
  for (u32 i = 0; i < 128; ++i) t.v[i] = u16(pow17(bitrev7(i)));
  return t;
}
constexpr Table make_gammas() {
  Table t{};
  for (u32 i = 0; i < 128; ++i) t.v[i] = u16(pow17(2 * bitrev7(i) + 1));
  return t;
}
inline constexpr Table kZetas = make_zetas();
inline constexpr Table kGammas = make_gammas();
#if defined(__CUDACC__)
__constant__ constexpr Table kZetasGpu = make_zetas();
__constant__ constexpr Table kGammasGpu = make_gammas();
#endif
}  // namespace detail

MLKEM_HD u32 zeta(int i) {
#if defined(__CUDA_ARCH__)
  return detail::kZetasGpu.v[i];
#else
  return detail::kZetas.v[i];
#endif
}
MLKEM_HD u32 gamma(int i) {
#if defined(__CUDA_ARCH__)
  return detail::kGammasGpu.v[i];
#else
  return detail::kGammas.v[i];
#endif
}

// Algorithm 9. Input and output are below q. In between, values grow by at most q per layer, so after
// seven layers they are below 8q = 26632, which still fits in 16 bits. Only the products are reduced.
MLKEM_HD void ntt(Poly& f) {
  int i = 1;
  for (int len = 128; len >= 2; len /= 2) {
    for (int start = 0; start < kN; start += 2 * len) {
      const u32 z = zeta(i++);
      for (int j = start; j < start + len; ++j) {
        const u32 a = f.c[j], t = reduce(z * f.c[j + len]);
        f.c[j] = u16(a + t);
        f.c[j + len] = u16(a + kQ - t);
      }
    }
  }
  for (int j = 0; j < kN; ++j) f.c[j] = u16(reduce(f.c[j]));
}

// Algorithm 10. Input and output are below q. The sums double in size each layer, so they are reduced
// once, in the fifth layer, where they would no longer fit in 16 bits.
MLKEM_HD void inverse_ntt(Poly& f) {
  int i = 127;
  u32 bound = kQ;  // every coefficient is below this
  for (int len = 2; len <= 128; len *= 2) {
    const bool shrink = len == 32;
    for (int start = 0; start < kN; start += 2 * len) {
      const u32 z = zeta(i--);
      for (int j = start; j < start + len; ++j) {
        const u32 a = f.c[j], b = f.c[j + len];
        f.c[j] = u16(shrink ? reduce(a + b) : a + b);
        f.c[j + len] = u16(reduce(z * (b + bound - a)));
      }
    }
    bound = shrink ? kQ : 2 * bound;
  }
  for (int j = 0; j < kN; ++j) f.c[j] = u16(reduce(f.c[j] * 3303u));  // 3303 = 128^-1 mod q
}

MLKEM_HD void clear(Accumulator& acc) {
  for (int i = 0; i < kN; ++i) acc.c[i] = 0;
}

// acc += f * g in the transform domain (Algorithms 11 and 12). Each call adds less than 2q^2, so 193
// calls fit in 32 bits. ML-KEM needs at most four.
MLKEM_HD void multiply_add(Accumulator& acc, const Poly& f, const Poly& g) {
  for (int i = 0; i < 128; ++i) {
    const u32 a0 = f.c[2 * i], a1 = f.c[2 * i + 1], b0 = g.c[2 * i], b1 = g.c[2 * i + 1];
    acc.c[2 * i] += a0 * b0 + reduce(a1 * b1) * gamma(i);
    acc.c[2 * i + 1] += a0 * b1 + a1 * b0;
  }
}

MLKEM_HD void reduce_into(Poly& f, const Accumulator& acc) {
  for (int i = 0; i < kN; ++i) f.c[i] = u16(reduce(acc.c[i]));
}

}  // namespace mlkem
