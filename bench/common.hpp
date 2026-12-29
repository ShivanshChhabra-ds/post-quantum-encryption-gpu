// Timing and CSV output shared by the benchmarks.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

#include "mlkem/dispatch.hpp"

namespace bench {

struct Timing {
  double median_us, p20_us, p80_us;
  int runs;
};

// Runs fn at least five times and for at least min_ms, after one untimed warm-up run.
template <class Fn>
Timing time(Fn fn, double min_ms = 150, int max_runs = 2000) {
  using clock = std::chrono::steady_clock;
  fn();
  std::vector<double> us;
  double total = 0;
  while (int(us.size()) < 5 || (total < min_ms * 1e3 && int(us.size()) < max_runs)) {
    const auto t0 = clock::now();
    fn();
    us.push_back(std::chrono::duration<double, std::micro>(clock::now() - t0).count());
    total += us.back();
  }
  std::sort(us.begin(), us.end());
  auto at = [&](double q) { return us[std::size_t(q * double(us.size() - 1))]; };
  return {at(0.5), at(0.2), at(0.8), int(us.size())};
}

inline void header() { std::puts("impl,variant,set,op,batch,median_us,p20_us,p80_us,runs,ops_per_s"); }

inline void row(const char* impl, const char* variant, mlkem::ParamSet ps, const char* op, std::size_t batch, Timing t) {
  std::printf("%s,%s,%d,%s,%zu,%.3f,%.3f,%.3f,%d,%.0f\n", impl, variant, int(ps), op, batch, t.median_us, t.p20_us,
              t.p80_us, t.runs, double(batch) / t.median_us * 1e6);
  std::fflush(stdout);
}

// Fixed-seed data for timing only. Real keys need a cryptographic random generator.
inline std::vector<mlkem::u64> test_data(std::size_t words, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::vector<mlkem::u64> v(words);
  for (auto& x : v) x = rng();
  return v;
}

inline constexpr mlkem::ParamSet kAllSets[] = {mlkem::ParamSet::k512, mlkem::ParamSet::k768, mlkem::ParamSet::k1024};

}  // namespace bench
