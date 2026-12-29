// CPU timings: this repository on one thread and on all threads, and liboqs if it was found.
#include <cstring>
#include <iostream>

#include "common.hpp"
#include "mlkem/cpu.hpp"
#include "stages.hpp"
#ifdef HAVE_LIBOQS
#include <oqs/oqs.h>
#endif

using namespace mlkem;

template <class P>
void run(ParamSet ps, std::size_t n, unsigned threads, const char* variant) {
  const auto d = bench::test_data(4 * n, 1), z = bench::test_data(4 * n, 2), m = bench::test_data(4 * n, 3);
  std::vector<u64> ek(P::ek_words * n), dk(P::dk_words * n), ct(P::ct_words * n), ss(4 * n), ss2(4 * n);
  auto t = bench::time([&] { cpu::keygen<P>(n, d.data(), z.data(), ek.data(), dk.data(), threads); });
  bench::row("this", variant, ps, "keygen", n, t);
  t = bench::time([&] { cpu::encaps<P>(n, ek.data(), m.data(), ct.data(), ss.data(), threads); });
  bench::row("this", variant, ps, "encaps", n, t);
  t = bench::time([&] { cpu::decaps<P>(n, dk.data(), ct.data(), ss2.data(), threads); });
  bench::row("this", variant, ps, "decaps", n, t);
  if (ss != ss2) throw std::runtime_error("shared secrets differ");
}

#ifdef HAVE_LIBOQS
void run_liboqs(ParamSet ps, std::size_t n, unsigned threads, const char* variant) {
  OQS_KEM* kem = OQS_KEM_new(("ML-KEM-" + std::to_string(int(ps))).c_str());
  if (kem == nullptr) throw std::runtime_error("liboqs has no such KEM");
  const auto seeds = bench::test_data(8 * n, 1), m = bench::test_data(4 * n, 3);
  const auto* s = reinterpret_cast<const std::uint8_t*>(seeds.data());
  const auto* mb = reinterpret_cast<const std::uint8_t*>(m.data());
  const std::size_t E = kem->length_public_key, D = kem->length_secret_key, C = kem->length_ciphertext;
  std::vector<std::uint8_t> ek(E * n), dk(D * n), ct(C * n), ss(32 * n), ss2(32 * n);
  auto t = bench::time([&] {
    cpu::parallel_for(n, threads, [&](std::size_t i) { OQS_KEM_keypair_derand(kem, &ek[E * i], &dk[D * i], s + 64 * i); });
  });
  bench::row("liboqs", variant, ps, "keygen", n, t);
  t = bench::time([&] {
    cpu::parallel_for(n, threads, [&](std::size_t i) { OQS_KEM_encaps_derand(kem, &ct[C * i], &ss[32 * i], &ek[E * i], mb + 32 * i); });
  });
  bench::row("liboqs", variant, ps, "encaps", n, t);
  t = bench::time([&] {
    cpu::parallel_for(n, threads, [&](std::size_t i) { OQS_KEM_decaps(kem, &ss2[32 * i], &ct[C * i], &dk[D * i]); });
  });
  bench::row("liboqs", variant, ps, "decaps", n, t);
  if (ss != ss2) throw std::runtime_error("liboqs shared secrets differ");

  // Same seeds, so both libraries must produce the same bytes.
  dispatch(ps, [&](auto p) {
    using P = decltype(p);
    std::vector<u64> e(P::ek_words), k(P::dk_words), c(P::ct_words), x(4);
    keygen<P>(ConstView{seeds.data()}, ConstView{seeds.data() + 4}, View{e.data()}, View{k.data()});
    encaps<P>(ConstView{e.data()}, ConstView{m.data()}, View{c.data()}, View{x.data()});
    if (std::memcmp(e.data(), ek.data(), E) || std::memcmp(k.data(), dk.data(), D) || std::memcmp(c.data(), ct.data(), C) ||
        std::memcmp(x.data(), ss.data(), 32)) {
      throw std::runtime_error("this repository and liboqs disagree");
    }
  });
  OQS_KEM_free(kem);
}
#endif

int main() try {
  const unsigned all = std::max(1u, std::thread::hardware_concurrency());
  const std::string many = std::to_string(all) + "_threads";
  bench::header();
  for (ParamSet ps : bench::kAllSets) {
    dispatch(ps, [&](auto p) {
      run<decltype(p)>(ps, 64, 1, "1_thread");
      run<decltype(p)>(ps, 4096, all, many.c_str());
    });
#ifdef HAVE_LIBOQS
    run_liboqs(ps, 64, 1, "1_thread");
    run_liboqs(ps, 4096, all, many.c_str());
#endif
  }
  bench::for_each_stage([](auto stage) {
    using S = decltype(stage);
    bench::StageState st;
    bench::init(st, 1);
    constexpr int reps = 2000;
    const auto t = bench::time([&] { for (int r = 0; r < reps; ++r) S::run(st, r); }, 30);
    volatile u64 sink = st.f.c[0] + st.seed[0];
    (void)sink;
    std::fprintf(stderr, "stage,cpu,%s,%.1f,%d,%d,%d\n", S::name, t.median_us * 1e3 / reps, S::per_op.keygen,
                 S::per_op.encaps, S::per_op.decaps);
  });
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
