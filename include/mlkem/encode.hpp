// Packing, compression and sampling (FIPS 203, section 4.2).
#pragma once
#include "mlkem/common.hpp"
#include "mlkem/keccak.hpp"
#include "mlkem/ntt.hpp"

namespace mlkem {

// Algorithm 5. Writes 256 values of D bits to 4*D words; value(i) returns value i.
template <int D, class Sink, class ValueFn>
MLKEM_HD void pack(const Sink& out, ValueFn value) {
  u64 acc = 0;
  int fill = 0, w = 0;
  for (int i = 0; i < kN; ++i) {
    const u64 v = value(i);
    acc |= v << fill;
    fill += D;
    if (fill >= 64) {
      fill -= 64;
      out.store(w++, acc);
      acc = fill == 0 ? 0 : v >> (D - fill);
    }
  }
}

// Algorithm 6. Reads 256 values of D bits and calls use(i, value).
template <int D, class Source, class UseFn>
MLKEM_HD void unpack(const Source& in, UseFn use) {
  u64 word = 0;
  int left = 0, w = 0;
  for (int i = 0; i < kN; ++i) {
    u64 v = word;
    if (left < D) {
      word = in.load(w++);
      v |= word << left;
      word >>= D - left;  // D - left is at most 12
      left += 64 - D;
    } else {
      word >>= D;
      left -= D;
    }
    use(i, u32(v & ((u64(1) << D) - 1)));
  }
}

// round(2^D * x / q) mod 2^D for x < q. Uses a multiplication instead of a division: on many CPUs a
// division takes longer for some inputs than for others, and x can be secret (the KyberSlash attack).
// tests/test_arithmetic.cpp checks every input.
template <int D>
MLKEM_HD u32 compress(u32 x) {
  constexpr u64 m = ((u64(1) << 38) + 2 * kQ - 1) / (2 * kQ);
  return u32(((u64((x << (D + 1)) + kQ) * m) >> 38) & ((1u << D) - 1));
}

template <int D>
MLKEM_HD u32 decompress(u32 y) {
  return (2 * y * kQ + (1u << D)) >> (D + 1);
}

template <class Source>
MLKEM_HD void decode12(Poly& f, const Source& in) {
  unpack<12>(in, [&](int i, u32 v) { f.c[i] = u16(subtract_q_once(v)); });
}

template <class Sink>
MLKEM_HD void encode12(const Sink& out, const Poly& f) {
  pack<12>(out, [&](int i) { return u64(f.c[i]); });
}

// Algorithm 7: entry (row, col) of the public matrix. The seed is public, so branching is fine.
MLKEM_HD void sample_matrix_entry(Poly& f, const u64* rho, int row, int col) {
  KeccakState st = absorb_seed<kRateShake128>(kShake, rho, u64(col) | (u64(row) << 8), 2);
  int n = 0;
  while (true) {
    MLKEM_UNROLL
    for (int g = 0; g < kRateShake128 / 3; ++g) {  // 3 words hold 16 candidates of 12 bits
      const u64 w0 = st.s[3 * g], w1 = st.s[3 * g + 1], w2 = st.s[3 * g + 2];
      const u64 lo = w0, mid = (w0 >> 48) | (w1 << 16), hi = (w1 >> 32) | (w2 << 32), top = w2 >> 16;
      const u64 part[4] = {lo, mid, hi, top};  // 48 bits each
      MLKEM_UNROLL
      for (int j = 0; j < 16; ++j) {
        const u32 v = u32(part[j / 4] >> (12 * (j % 4))) & 0xfff;
        if (v < kQ && n < kN) f.c[n++] = u16(v);
      }
    }
    if (n == kN) return;
    keccak_f(st);
  }
}

// Algorithm 8 applied to PRF(seed, nonce): small coefficients from a centred binomial distribution.
template <int Eta>
MLKEM_HD void sample_noise(Poly& f, const u64* seed, int nonce) {
  static_assert(Eta == 2 || Eta == 3);
  KeccakState st = absorb_seed<kRate256>(kShake, seed, u64(nonce), 1);
  constexpr int words = 8 * Eta;  // 16 fit in the first block, 24 need a second one
  u64 buf[words];
  MLKEM_UNROLL
  for (int i = 0; i < (words < kRate256 ? words : kRate256); ++i) buf[i] = st.s[i];
  if constexpr (words > kRate256) {
    keccak_f(st);
    MLKEM_UNROLL
    for (int i = kRate256; i < words; ++i) buf[i] = st.s[i - kRate256];
  }
  unpack<2 * Eta>(ConstView{buf}, [&](int i, u32 v) {
    u32 x = 0, y = 0;
    MLKEM_UNROLL
    for (int b = 0; b < Eta; ++b) {
      x += (v >> b) & 1;
      y += (v >> (b + Eta)) & 1;
    }
    f.c[i] = u16(subtract_q_once(x + kQ - y));
  });
}

}  // namespace mlkem
