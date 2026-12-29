// ML-KEM key generation, encapsulation and decapsulation for one item (FIPS 203, sections 5 to 7).
// The caller supplies the randomness.
#pragma once
#include "mlkem/common.hpp"
#include "mlkem/encode.hpp"
#include "mlkem/keccak.hpp"
#include "mlkem/ntt.hpp"

namespace mlkem {

struct Seed {
  u64 w[4];
};

MLKEM_HD Seed first_words(const KeccakState& st, int offset = 0) {
  return {{st.s[offset], st.s[offset + 1], st.s[offset + 2], st.s[offset + 3]}};
}

template <class Source>
MLKEM_HD Seed load_seed(const Source& in) {
  return {{in.load(0), in.load(1), in.load(2), in.load(3)}};
}

template <class Sink>
MLKEM_HD void store_seed(const Sink& out, const Seed& s) {
  MLKEM_UNROLL
  for (int i = 0; i < 4; ++i) out.store(i, s.w[i]);
}

template <class P, class Source>
MLKEM_HD Seed hash_ek(const Source& ek) {  // H(ek)
  return first_words(absorb<kRate256, P::ek_words>(kSha3, [&](int i) { return ek.load(i); }));
}

MLKEM_HD KeccakState hash_g(const Seed& a, const Seed& b) {  // G(a || b)
  return absorb<kRateSha3_512, 8>(kSha3, [&](int i) { return i < 4 ? a.w[i & 3] : b.w[i & 3]; });
}

// Accepts the words of a ciphertext and records whether any differs from an existing one. Decapsulation
// re-encrypts straight into this, so the second ciphertext is never stored.
template <class Source>
struct Comparer {
  Source want;
  u64* diff;
  MLKEM_HD void store(std::size_t i, u64 w) const { *diff |= w ^ want.load(i); }
  MLKEM_HD Comparer at(std::size_t i) const { return {want.at(i), diff}; }
};

// Algorithm 14. Writes the ciphertext to `out`.
template <class P, class Source, class Sink>
MLKEM_HD void pke_encrypt(const Source& ek, const Seed& m, const Seed& r, const Sink& out) {
  Poly y[P::K], f;
  Accumulator acc;
  for (int i = 0; i < P::K; ++i) {
    sample_noise<P::eta1>(y[i], r.w, i);
    ntt(y[i]);
  }
  Seed rho = load_seed(ek.at(P::K * P::poly_words));
  for (int i = 0; i < P::K; ++i) {  // u = NTT^-1(A^T y) + e1
    clear(acc);
    for (int j = 0; j < P::K; ++j) {
      sample_matrix_entry(f, rho.w, j, i);
      multiply_add(acc, f, y[j]);
    }
    Poly u;
    reduce_into(u, acc);
    inverse_ntt(u);
    sample_noise<P::eta2>(f, r.w, P::K + i);
    pack<P::du>(out.at(4 * P::du * i), [&](int n) { return u64(compress<P::du>(subtract_q_once(u32(u.c[n]) + f.c[n]))); });
  }
  clear(acc);  // v = NTT^-1(t^T y) + e2 + message
  for (int i = 0; i < P::K; ++i) {
    decode12(f, ek.at(i * P::poly_words));
    multiply_add(acc, f, y[i]);
  }
  Poly v;
  reduce_into(v, acc);
  inverse_ntt(v);
  sample_noise<P::eta2>(f, r.w, 2 * P::K);
  pack<P::dv>(out.at(4 * P::du * P::K), [&](int n) {
    const u32 bit = u32(hide((m.w[n / 64] >> (n % 64)) & 1));
    const u32 mu = (0u - bit) & ((kQ + 1) / 2);
    return u64(compress<P::dv>(subtract_q_once(subtract_q_once(u32(v.c[n]) + f.c[n]) + mu)));
  });
}

// Algorithm 15.
template <class P, class Source>
MLKEM_HD Seed pke_decrypt(const Source& dk, const Source& ct) {
  Poly f, g;
  Accumulator acc;
  clear(acc);
  for (int i = 0; i < P::K; ++i) {
    unpack<P::du>(ct.at(4 * P::du * i), [&](int n, u32 v) { f.c[n] = u16(decompress<P::du>(v)); });
    ntt(f);
    decode12(g, dk.at(i * P::poly_words));
    multiply_add(acc, g, f);
  }
  reduce_into(f, acc);
  inverse_ntt(f);
  Seed m{};
  unpack<P::dv>(ct.at(4 * P::du * P::K), [&](int n, u32 v) {
    const u32 w = subtract_q_once(decompress<P::dv>(v) + kQ - f.c[n]);
    m.w[n / 64] |= u64(compress<1>(w)) << (n % 64);
  });
  return m;
}

// Algorithm 16. d and z are 32 random bytes each.
template <class P>
MLKEM_HD void keygen(ConstView d, ConstView z, View ek, View dk) {
  const Seed ds = load_seed(d);
  const KeccakState g = absorb_seed<kRateSha3_512>(kSha3, ds.w, u64(P::K), 1);
  const Seed rho = first_words(g), sigma = first_words(g, 4);
  MLKEM_DECLASSIFY(&rho, sizeof rho);

  Poly s[P::K], f;
  for (int i = 0; i < P::K; ++i) {
    sample_noise<P::eta1>(s[i], sigma.w, i);
    ntt(s[i]);
    encode12(dk.at(i * P::poly_words), s[i]);
  }
  for (int i = 0; i < P::K; ++i) {  // t = A s + e
    Accumulator acc;
    clear(acc);
    for (int j = 0; j < P::K; ++j) {
      sample_matrix_entry(f, rho.w, i, j);
      multiply_add(acc, f, s[j]);
    }
    sample_noise<P::eta1>(f, sigma.w, P::K + i);
    ntt(f);
    for (int n = 0; n < kN; ++n) f.c[n] = u16(reduce(acc.c[n] + f.c[n]));
    encode12(ek.at(i * P::poly_words), f);
  }
  store_seed(ek.at(P::K * P::poly_words), rho);

  const View dk_ek = dk.at(P::K * P::poly_words);
  for (int i = 0; i < P::ek_words; ++i) dk_ek.store(i, ek.load(i));
  store_seed(dk_ek.at(P::ek_words), hash_ek<P>(ek));
  store_seed(dk_ek.at(P::ek_words + 4), load_seed(z));
}

// Algorithm 17. m is 32 random bytes. Call check_ek first if ek comes from outside.
template <class P>
MLKEM_HD void encaps(ConstView ek, ConstView m, View ct, View ss) {
  const Seed ms = load_seed(m);
  const KeccakState g = hash_g(ms, hash_ek<P>(ek));
  pke_encrypt<P>(ek, ms, first_words(g, 4), ct);
  store_seed(ss, first_words(g));
}

// Algorithm 18. A bad ciphertext gives a pseudorandom secret, not an error, and takes the same time.
template <class P>
MLKEM_HD void decaps(ConstView dk, ConstView ct, View ss) {
  const ConstView ek = dk.at(P::K * P::poly_words), h = ek.at(P::ek_words), z = h.at(4);
  const Seed m = pke_decrypt<P>(dk, ct);
  const KeccakState g = hash_g(m, load_seed(h));
  const Seed reject = first_words(absorb<kRate256, 4 + P::ct_words>(
      kShake, [&](int i) { return i < 4 ? z.load(i) : ct.load(i - 4); }));
  u64 diff = 0;
  pke_encrypt<P>(ek, m, first_words(g, 4), Comparer<ConstView>{ct, &diff});
  const u64 mask = 0 - hide((diff | (0 - diff)) >> 63);  // all ones if anything differed
  MLKEM_UNROLL
  for (int i = 0; i < 4; ++i) ss.store(i, g.s[i] ^ (mask & (g.s[i] ^ reject.w[i])));
}

// The input checks of section 7.2 and 7.3.
template <class P>
MLKEM_HD bool check_ek(ConstView ek) {  // every coefficient must be below q
  bool ok = true;
  for (int i = 0; i < P::K; ++i) {
    unpack<12>(ek.at(i * P::poly_words), [&](int, u32 v) { ok &= v < kQ; });
  }
  return ok;
}

template <class P>
MLKEM_HD bool check_dk(ConstView dk) {  // the stored hash must match the stored public key
  const ConstView ek = dk.at(P::K * P::poly_words);
  const Seed h = hash_ek<P>(ek), want = load_seed(ek.at(P::ek_words));
  u64 diff = 0;
  for (int i = 0; i < 4; ++i) diff |= h.w[i] ^ want.w[i];
  return diff == 0;
}

}  // namespace mlkem
