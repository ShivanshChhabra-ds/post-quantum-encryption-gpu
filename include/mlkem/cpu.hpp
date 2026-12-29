// Batch ML-KEM on the CPU, one item at a time per thread. Buffers are packed: item i starts at
// i * words_per_item.
#pragma once
#include <algorithm>
#include <thread>
#include <vector>

#include "mlkem/kem.hpp"

namespace mlkem::cpu {

template <class Fn>
void parallel_for(std::size_t n, unsigned threads, Fn fn) {
  threads = unsigned(std::max<std::size_t>(1, std::min<std::size_t>(threads, n)));
  auto work = [&](unsigned t) {
    for (std::size_t i = n * t / threads; i < n * (t + 1) / threads; ++i) fn(i);
  };
  std::vector<std::thread> pool;
  for (unsigned t = 1; t < threads; ++t) pool.emplace_back(work, t);
  work(0);
  for (auto& t : pool) t.join();
}

template <class P>
void keygen(std::size_t n, const u64* d, const u64* z, u64* ek, u64* dk, unsigned threads = 1) {
  parallel_for(n, threads, [&](std::size_t i) {
    mlkem::keygen<P>(ConstView{d + 4 * i}, ConstView{z + 4 * i}, View{ek + P::ek_words * i}, View{dk + P::dk_words * i});
  });
}

template <class P>
void encaps(std::size_t n, const u64* ek, const u64* m, u64* ct, u64* ss, unsigned threads = 1) {
  parallel_for(n, threads, [&](std::size_t i) {
    mlkem::encaps<P>(ConstView{ek + P::ek_words * i}, ConstView{m + 4 * i}, View{ct + P::ct_words * i}, View{ss + 4 * i});
  });
}

template <class P>
void decaps(std::size_t n, const u64* dk, const u64* ct, u64* ss, unsigned threads = 1) {
  parallel_for(n, threads, [&](std::size_t i) {
    mlkem::decaps<P>(ConstView{dk + P::dk_words * i}, ConstView{ct + P::ct_words * i}, View{ss + 4 * i});
  });
}

}  // namespace mlkem::cpu
