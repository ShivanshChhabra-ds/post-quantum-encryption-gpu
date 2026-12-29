// One GPU thread runs one complete ML-KEM operation, using the same functions as the CPU build.
#include "mlkem/gpu.hpp"

#include "mlkem/kem.hpp"

namespace mlkem::gpu {
namespace {

constexpr int kBlock = 128;

struct Slot {  // where this thread's item lives
  std::size_t i, n;
  bool interleaved;
  __device__ ConstView in(const u64* p, int words) const {
    return interleaved ? ConstView{p + i, n} : ConstView{p + i * words, 1};
  }
  __device__ View out(u64* p, int words) const {
    return interleaved ? View{p + i, n} : View{p + i * words, 1};
  }
};

template <bool Interleaved>
__device__ Slot slot(std::size_t n) {
  return {std::size_t(blockIdx.x) * kBlock + threadIdx.x, n, Interleaved};
}

template <class P, bool I>
__global__ void keygen_kernel(std::size_t n, const u64* d, const u64* z, u64* ek, u64* dk) {
  const Slot s = slot<I>(n);
  if (s.i >= n) return;
  mlkem::keygen<P>(s.in(d, 4), s.in(z, 4), s.out(ek, P::ek_words), s.out(dk, P::dk_words));
}

template <class P, bool I>
__global__ void encaps_kernel(std::size_t n, const u64* ek, const u64* m, u64* ct, u64* ss) {
  const Slot s = slot<I>(n);
  if (s.i >= n) return;
  mlkem::encaps<P>(s.in(ek, P::ek_words), s.in(m, 4), s.out(ct, P::ct_words), s.out(ss, 4));
}

template <class P, bool I>
__global__ void decaps_kernel(std::size_t n, const u64* dk, const u64* ct, u64* ss) {
  const Slot s = slot<I>(n);
  if (s.i >= n) return;
  mlkem::decaps<P>(s.in(dk, P::dk_words), s.in(ct, P::ct_words), s.out(ss, 4));
}

unsigned blocks(std::size_t n) { return unsigned((n + kBlock - 1) / kBlock); }

}  // namespace

void keygen(ParamSet ps, Layout layout, std::size_t n, const u64* d, const u64* z, u64* ek, u64* dk,
            cudaStream_t stream) {
  if (n == 0) return;
  dispatch(ps, [&](auto p) {
    using P = decltype(p);
    if (layout == Layout::interleaved) {
      keygen_kernel<P, true><<<blocks(n), kBlock, 0, stream>>>(n, d, z, ek, dk);
    } else {
      keygen_kernel<P, false><<<blocks(n), kBlock, 0, stream>>>(n, d, z, ek, dk);
    }
  });
  check(cudaGetLastError(), "keygen launch");
}

void encaps(ParamSet ps, Layout layout, std::size_t n, const u64* ek, const u64* m, u64* ct, u64* ss,
            cudaStream_t stream) {
  if (n == 0) return;
  dispatch(ps, [&](auto p) {
    using P = decltype(p);
    if (layout == Layout::interleaved) {
      encaps_kernel<P, true><<<blocks(n), kBlock, 0, stream>>>(n, ek, m, ct, ss);
    } else {
      encaps_kernel<P, false><<<blocks(n), kBlock, 0, stream>>>(n, ek, m, ct, ss);
    }
  });
  check(cudaGetLastError(), "encaps launch");
}

void decaps(ParamSet ps, Layout layout, std::size_t n, const u64* dk, const u64* ct, u64* ss,
            cudaStream_t stream) {
  if (n == 0) return;
  dispatch(ps, [&](auto p) {
    using P = decltype(p);
    if (layout == Layout::interleaved) {
      decaps_kernel<P, true><<<blocks(n), kBlock, 0, stream>>>(n, dk, ct, ss);
    } else {
      decaps_kernel<P, false><<<blocks(n), kBlock, 0, stream>>>(n, dk, ct, ss);
    }
  });
  check(cudaGetLastError(), "decaps launch");
}

}  // namespace mlkem::gpu
