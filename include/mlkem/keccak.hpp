// SHA-3 and SHAKE (FIPS 202), working on 64-bit words instead of bytes.
#pragma once
#include "mlkem/common.hpp"

namespace mlkem {

MLKEM_HD u64 rotl(u64 x, int n) { return n == 0 ? x : (x << n) | (x >> (64 - n)); }

struct KeccakState {
  u64 s[25];
};

namespace detail {
struct RoundConstants {
  u64 v[24];
};
inline constexpr RoundConstants kRc = {{
    0x0000000000000001, 0x0000000000008082, 0x800000000000808a, 0x8000000080008000, 0x000000000000808b,
    0x0000000080000001, 0x8000000080008081, 0x8000000000008009, 0x000000000000008a, 0x0000000000000088,
    0x0000000080008009, 0x000000008000000a, 0x000000008000808b, 0x800000000000008b, 0x8000000000008089,
    0x8000000000008003, 0x8000000000008002, 0x8000000000000080, 0x000000000000800a, 0x800000008000000a,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008}};
#if defined(__CUDACC__)
__constant__ constexpr RoundConstants kRcGpu = kRc;
#endif
}  // namespace detail

MLKEM_HD u64 round_constant(int r) {
#if defined(__CUDA_ARCH__)
  return detail::kRcGpu.v[r];
#else
  return detail::kRc.v[r];
#endif
}

MLKEM_HD void keccak_f(KeccakState& st) {
  // Lane i moves to pi[i] and is rotated by rho[i].
  constexpr int rho[25] = {0,  1,  62, 28, 27, 36, 44, 6,  55, 20, 3,  10, 43,
                           25, 39, 41, 45, 15, 21, 8,  18, 2,  61, 56, 14};
  constexpr int pi[25] = {0, 10, 20, 5, 15, 16, 1, 11, 21, 6, 7, 17, 2, 12, 22, 23, 8, 18, 3, 13, 14, 24, 9, 19, 4};
  u64* s = st.s;
  for (int round = 0; round < 24; ++round) {
    u64 c[5], b[25];
    MLKEM_UNROLL
    for (int x = 0; x < 5; ++x) c[x] = s[x] ^ s[x + 5] ^ s[x + 10] ^ s[x + 15] ^ s[x + 20];
    MLKEM_UNROLL
    for (int i = 0; i < 25; ++i) {
      const u64 d = c[(i % 5 + 4) % 5] ^ rotl(c[(i % 5 + 1) % 5], 1);
      b[pi[i]] = rotl(s[i] ^ d, rho[i]);
    }
    MLKEM_UNROLL
    for (int i = 0; i < 25; ++i) {
      const int row = i - i % 5;
      s[i] = b[i] ^ (~b[row + (i + 1) % 5] & b[row + (i + 2) % 5]);
    }
    s[0] ^= round_constant(round);
  }
}

inline constexpr u64 kSha3 = 0x06, kShake = 0x1f;  // domain separation bytes
inline constexpr int kRateShake128 = 21, kRate256 = 17, kRateSha3_512 = 9;  // in words

// Absorbs a message of exactly Words 64-bit words, where word(i) returns word i, and leaves the state
// ready to be read. The length is a template argument so that every state index is a constant.
template <int Rate, int Words, class WordFn>
MLKEM_HD KeccakState absorb(u64 domain, WordFn word) {
  KeccakState st;
  MLKEM_UNROLL
  for (int i = 0; i < 25; ++i) st.s[i] = 0;
  constexpr int full = Words / Rate, rest = Words % Rate;
  for (int b = 0; b < full; ++b) {
    MLKEM_UNROLL
    for (int i = 0; i < Rate; ++i) st.s[i] ^= word(b * Rate + i);
    keccak_f(st);
  }
  MLKEM_UNROLL
  for (int i = 0; i < rest; ++i) st.s[i] ^= word(full * Rate + i);
  st.s[rest] ^= domain;
  st.s[Rate - 1] ^= u64(1) << 63;
  keccak_f(st);
  return st;
}

// Absorbs a 32-byte seed followed by `extra_bytes` (1 or 2) bytes held in `extra`.
template <int Rate>
MLKEM_HD KeccakState absorb_seed(u64 domain, const u64* seed, u64 extra, int extra_bytes) {
  KeccakState st;
  MLKEM_UNROLL
  for (int i = 0; i < 25; ++i) st.s[i] = i < 4 ? seed[i] : 0;
  st.s[4] = extra | (domain << (8 * extra_bytes));
  st.s[Rate - 1] ^= u64(1) << 63;
  keccak_f(st);
  return st;
}

}  // namespace mlkem
