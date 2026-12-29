// The building blocks of ML-KEM, timed one at a time. For each stage, run(state) does the work once and
// per_op says how often one ML-KEM-768 operation needs it.
#pragma once
#include "mlkem/kem.hpp"

namespace bench {
using namespace mlkem;

// How often a stage runs in ML-KEM-768.
struct Counts {
  int keygen, encaps, decaps;
};

struct StageState {
  Poly f, g;
  Accumulator acc;
  u64 seed[4];
  u64 words[48];
};

MLKEM_HD void init(StageState& s, u64 x) {
  for (int i = 0; i < kN; ++i) {
    s.f.c[i] = u16((x + u64(i) * 7) % kQ);
    s.g.c[i] = u16((x + u64(i) * 11) % kQ);
    s.acc.c[i] = 0;
  }
  for (int i = 0; i < 4; ++i) s.seed[i] = x * 0x9e3779b97f4a7c15u + u64(i);
}

struct SampleMatrix {
  static constexpr const char* name = "sample matrix entry (SHAKE128)";
  static constexpr Counts per_op{9, 9, 9};
  MLKEM_HD static void run(StageState& s, int r) { sample_matrix_entry(s.f, s.seed, r, r + 1); }
};
struct SampleNoise {
  static constexpr const char* name = "sample noise (SHAKE256)";
  static constexpr Counts per_op{6, 7, 7};
  MLKEM_HD static void run(StageState& s, int r) { sample_noise<2>(s.f, s.seed, r); }
};
struct Ntt {
  static constexpr const char* name = "NTT";
  static constexpr Counts per_op{6, 3, 6};
  MLKEM_HD static void run(StageState& s, int) { ntt(s.f); }
};
struct InverseNtt {
  static constexpr const char* name = "inverse NTT";
  static constexpr Counts per_op{0, 4, 5};
  MLKEM_HD static void run(StageState& s, int) { inverse_ntt(s.f); }
};
struct MultiplyAdd {
  static constexpr const char* name = "multiply and add";
  static constexpr Counts per_op{9, 12, 15};
  MLKEM_HD static void run(StageState& s, int) {
    multiply_add(s.acc, s.f, s.g);
    s.f.c[0] = u16(s.acc.c[0] & 0x7ff);
  }
};
struct Pack {
  static constexpr const char* name = "pack or unpack 12-bit";
  static constexpr Counts per_op{6, 7, 14};
  MLKEM_HD static void run(StageState& s, int) {
    encode12(View{s.words}, s.f);
    s.f.c[1] = u16(s.words[3] & 0x7ff);
  }
};
struct Keccak {
  static constexpr const char* name = "hashing keys (SHA-3), per block";
  static constexpr Counts per_op{10, 10, 10};  // G, H and J
  MLKEM_HD static void run(StageState& s, int) {
    KeccakState st = absorb_seed<kRate256>(kSha3, s.seed, 1, 1);
    s.seed[0] = st.s[0];
  }
};

template <class Fn>
void for_each_stage(Fn fn) {
  fn(SampleMatrix{}), fn(SampleNoise{}), fn(Ntt{}), fn(InverseNtt{}), fn(MultiplyAdd{}), fn(Pack{}), fn(Keccak{});
}

}  // namespace bench
