// NIST cases on the GPU in both memory layouts, then a larger random batch compared with the CPU.
#include <iostream>
#include <map>
#include <memory>
#include <random>

#include "kat.hpp"
#include "mlkem/cpu.hpp"
#include "mlkem/gpu.hpp"

using namespace mlkem;
using gpu::Layout;
using Words = std::vector<u64>;

namespace {

Words transpose(const Words& in, std::size_t n, bool to_interleaved) {
  Words out(in.size());
  const std::size_t w = in.size() / n;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < w; ++j) {
      (to_interleaved ? out[j * n + i] : out[i * w + j]) = to_interleaved ? in[i * w + j] : in[j * n + i];
    }
  }
  return out;
}

// Uploads packed inputs, runs `op` in the given layout, returns packed outputs.
template <class Op>
std::vector<Words> run(Layout layout, std::size_t n, const std::vector<Words>& in, const std::vector<int>& out_words, Op op) {
  const bool il = layout == Layout::interleaved;
  std::vector<std::unique_ptr<gpu::Buffer>> bufs;
  std::vector<u64*> p;
  for (const auto& w : in) {
    bufs.push_back(std::make_unique<gpu::Buffer>(w.size()));
    bufs.back()->upload(il ? transpose(w, n, true).data() : w.data());
    p.push_back(bufs.back()->get());
  }
  for (int w : out_words) {
    bufs.push_back(std::make_unique<gpu::Buffer>(w * n));
    p.push_back(bufs.back()->get());
  }
  op(p);
  gpu::check(cudaDeviceSynchronize(), "kernel");
  std::vector<Words> out;
  for (std::size_t k = 0; k < out_words.size(); ++k) {
    Words w(out_words[k] * n);
    bufs[in.size() + k]->download(w.data());
    out.push_back(il ? transpose(w, n, false) : w);
  }
  return out;
}

template <class P>
std::vector<Words> run_function(const std::string& fn, ParamSet ps, Layout l, std::size_t n, const std::vector<Words>& in) {
  if (fn == "keyGen") {
    return run(l, n, in, {P::ek_words, P::dk_words}, [&](auto& p) { gpu::keygen(ps, l, n, p[0], p[1], p[2], p[3]); });
  }
  if (fn == "encapsulation") {
    return run(l, n, in, {P::ct_words, 4}, [&](auto& p) { gpu::encaps(ps, l, n, p[0], p[1], p[2], p[3]); });
  }
  return run(l, n, in, {4}, [&](auto& p) { gpu::decaps(ps, l, n, p[0], p[1], p[2]); });
}

template <class P>
bool compare_with_cpu(ParamSet ps, Layout l, std::size_t n) {
  std::mt19937_64 rng(n);
  auto random = [&](std::size_t words) {
    Words w(words);
    for (auto& x : w) x = rng();
    return w;
  };
  const Words d = random(4 * n), z = random(4 * n), m = random(4 * n);
  Words ek(P::ek_words * n), dk(P::dk_words * n), ct(P::ct_words * n), ss(4 * n), ss2(4 * n);
  const unsigned threads = std::max(1u, std::thread::hardware_concurrency());
  cpu::keygen<P>(n, d.data(), z.data(), ek.data(), dk.data(), threads);
  cpu::encaps<P>(n, ek.data(), m.data(), ct.data(), ss.data(), threads);
  if (run_function<P>("keyGen", ps, l, n, {d, z}) != std::vector<Words>{ek, dk}) return false;
  if (run_function<P>("encapsulation", ps, l, n, {ek, m}) != std::vector<Words>{ct, ss}) return false;
  for (std::size_t i = 0; i < n; i += 3) ct[P::ct_words * i + i % P::ct_words] ^= u64(1) << (i % 64);  // spoil a third
  cpu::decaps<P>(n, dk.data(), ct.data(), ss2.data(), threads);
  return run_function<P>("decapsulation", ps, l, n, {dk, ct}) == std::vector<Words>{ss2};
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) return 2;
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::cout << "no CUDA device, skipping\n";
    return 77;
  }
  // Group the cases, then run each group as one batch.
  std::map<std::pair<ParamSet, std::string>, std::vector<std::vector<Words>>> groups;
  for (const auto& t : load_kats(argv[1])) {
    if (t.function.find("Check") != std::string::npos) continue;  // input checks run on the CPU
    std::vector<Words> row;
    for (const auto& f : t.fields) row.push_back(from_hex(f));
    groups[{t.ps, t.function}].push_back(row);
  }
  int bad = 0;
  for (Layout l : {Layout::packed, Layout::interleaved}) {
    const char* name = l == Layout::packed ? "packed" : "interleaved";
    int cases = 0;
    for (const auto& [key, rows] : groups) {
      const auto& [ps, fn] = key;
      std::vector<Words> cols(rows[0].size());
      for (const auto& row : rows) {
        for (std::size_t c = 0; c < cols.size(); ++c) cols[c].insert(cols[c].end(), row[c].begin(), row[c].end());
      }
      const std::vector<Words> in(cols.begin(), cols.begin() + 2), want(cols.begin() + 2, cols.end());
      const bool ok = dispatch(ps, [&, ps = ps, &fn = fn, &rows = rows](auto p) {
        return run_function<decltype(p)>(fn, ps, l, rows.size(), in) == want;
      });
      if (!ok) std::cerr << "FAILED: ML-KEM-" << int(ps) << ' ' << fn << ' ' << name << '\n';
      bad += !ok;
      cases += int(rows.size());
    }
    std::cout << name << ": " << cases << " NIST cases\n";
    for (ParamSet ps : {ParamSet::k512, ParamSet::k768, ParamSet::k1024}) {
      for (std::size_t n : {1, 127, 5000}) {
        const bool ok = dispatch(ps, [&](auto p) { return compare_with_cpu<decltype(p)>(ps, l, n); });
        if (!ok) std::cerr << "FAILED: GPU and CPU differ, ML-KEM-" << int(ps) << ' ' << name << " n=" << n << '\n';
        bad += !ok;
      }
    }
  }
  std::cout << (bad ? "FAILED\n" : "GPU matches NIST and the CPU\n");
  return bad != 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
