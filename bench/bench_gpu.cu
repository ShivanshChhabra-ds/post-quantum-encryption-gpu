// GPU timings. "packed" and "interleaved" time the kernel alone, with data already on the GPU.
// "packed+copy" adds the transfers over PCIe from pinned memory, which is what a server would see.
#include <iostream>
#include <memory>

#include "common.hpp"
#include "mlkem/cpu.hpp"
#include "mlkem/gpu.hpp"
#include "stages.hpp"

using namespace mlkem;
using gpu::Buffer;
using gpu::Layout;

namespace {

void sync() { gpu::check(cudaDeviceSynchronize(), "kernel"); }

struct Pinned {
  u64* p = nullptr;
  explicit Pinned(std::size_t words) { gpu::check(cudaMallocHost(&p, 8 * words), "cudaMallocHost"); }
  ~Pinned() { cudaFreeHost(p); }
};

template <class P>
void run(ParamSet ps, std::size_t n) {
  Buffer d(4 * n), z(4 * n), m(4 * n), ek(P::ek_words * n), dk(P::dk_words * n), ct(P::ct_words * n), ss(4 * n), ss2(4 * n);
  d.upload(bench::test_data(4 * n, 1).data());
  z.upload(bench::test_data(4 * n, 2).data());
  m.upload(bench::test_data(4 * n, 3).data());
  for (Layout l : {Layout::interleaved, Layout::packed}) {
    const char* name = l == Layout::packed ? "packed" : "interleaved";
    auto t = bench::time([&] { gpu::keygen(ps, l, n, d.get(), z.get(), ek.get(), dk.get()), sync(); });
    bench::row("this_gpu", name, ps, "keygen", n, t);
    t = bench::time([&] { gpu::encaps(ps, l, n, ek.get(), m.get(), ct.get(), ss.get()), sync(); });
    bench::row("this_gpu", name, ps, "encaps", n, t);
    t = bench::time([&] { gpu::decaps(ps, l, n, dk.get(), ct.get(), ss2.get()), sync(); });
    bench::row("this_gpu", name, ps, "decaps", n, t);
    std::vector<u64> a(4 * n), b(4 * n);
    ss.download(a.data()), ss2.download(b.data());
    if (a != b) throw std::runtime_error("shared secrets differ");
  }
  // The buffers now hold packed data. Time each operation with its transfers.
  Pinned hd(4 * n), hz(4 * n), hek(P::ek_words * n), hdk(P::dk_words * n), hct(P::ct_words * n), hss(4 * n);
  ek.download(hek.p), dk.download(hdk.p), ct.download(hct.p), d.download(hd.p), z.download(hz.p);
  auto t = bench::time([&] {
    d.upload(hd.p), z.upload(hz.p);
    gpu::keygen(ps, Layout::packed, n, d.get(), z.get(), ek.get(), dk.get());
    ek.download(hek.p), dk.download(hdk.p);
  });
  bench::row("this_gpu", "packed+copy", ps, "keygen", n, t);
  t = bench::time([&] {
    ek.upload(hek.p), m.upload(hz.p);
    gpu::encaps(ps, Layout::packed, n, ek.get(), m.get(), ct.get(), ss.get());
    ct.download(hct.p), ss.download(hss.p);
  });
  bench::row("this_gpu", "packed+copy", ps, "encaps", n, t);
  t = bench::time([&] {
    dk.upload(hdk.p), ct.upload(hct.p);
    gpu::decaps(ps, Layout::packed, n, dk.get(), ct.get(), ss2.get());
    ss2.download(hss.p);
  });
  bench::row("this_gpu", "packed+copy", ps, "decaps", n, t);
}

template <class S>
__global__ void stage_kernel(int reps, u64* out) {
  bench::StageState st;
  const u64 id = u64(blockIdx.x) * blockDim.x + threadIdx.x;
  bench::init(st, id);
  for (int r = 0; r < reps; ++r) S::run(st, r);
  out[id] = st.f.c[id % kN] + st.seed[0] + st.words[id % 48] * (reps < 0);
}

}  // namespace

int main(int argc, char** argv) try {
  const std::size_t max_batch = argc > 1 ? std::stoull(argv[1]) : 65536;
  cudaDeviceProp prop;
  gpu::check(cudaGetDeviceProperties(&prop, 0), "no CUDA device");
  std::cerr << "gpu," << prop.name << ',' << prop.multiProcessorCount << " SMs\n";
  bench::header();
  for (ParamSet ps : bench::kAllSets) {
    for (std::size_t n : {1, 64, 1024, 4096, 16384, 65536, 262144}) {
      if (n > max_batch) break;
      dispatch(ps, [&](auto p) { run<decltype(p)>(ps, n); });
    }
  }
  constexpr int blocks = 256, reps = 20, n = blocks * 128;
  Buffer out(n);
  bench::for_each_stage([&](auto stage) {
    using S = decltype(stage);
    auto launch = [&](int r) {
      stage_kernel<S><<<blocks, 128>>>(r, out.get());
      sync();
    };
    const double with = bench::time([&] { launch(2 * reps); }).median_us;
    const double base = bench::time([&] { launch(reps); }).median_us;  // subtracts set-up and launch cost
    std::fprintf(stderr, "stage,gpu,%s,%.3f,%d,%d,%d\n", S::name, (with - base) * 1e3 / (double(reps) * n),
                 S::per_op.keygen, S::per_op.encaps, S::per_op.decaps);
  });
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
