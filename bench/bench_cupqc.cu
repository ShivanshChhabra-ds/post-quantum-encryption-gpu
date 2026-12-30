// The same measurements for NVIDIA's cuPQC library. tools/run_gpu.sh builds it when asked to.
// Follows examples/public_key/example_ml_kem.cu in github.com/NVIDIA/cuPQC.
#include <iostream>
#include <pk.hpp>

#include "common.hpp"
#include "mlkem/gpu.hpp"

using namespace cupqc;

template <class Op>
__global__ void keygen_kernel(uint8_t* ek, uint8_t* dk, uint8_t* work, uint8_t* entropy) {
  __shared__ uint8_t smem[Op::shared_memory_size];
  const size_t b = blockIdx.x;
  Op().execute(ek + b * Op::public_key_size, dk + b * Op::secret_key_size, entropy + b * Op::entropy_size,
               work + b * Op::workspace_size, smem);
}

template <class Op>
__global__ void encaps_kernel(uint8_t* ct, uint8_t* ss, const uint8_t* ek, uint8_t* work, uint8_t* entropy) {
  __shared__ uint8_t smem[Op::shared_memory_size];
  const size_t b = blockIdx.x;
  Op().execute(ct + b * Op::ciphertext_size, ss + b * Op::shared_secret_size, ek + b * Op::public_key_size,
               entropy + b * Op::entropy_size, work + b * Op::workspace_size, smem);
}

template <class Op>
__global__ void decaps_kernel(uint8_t* ss, const uint8_t* ct, const uint8_t* dk, uint8_t* work) {
  __shared__ uint8_t smem[Op::shared_memory_size];
  const size_t b = blockIdx.x;
  Op().execute(ss + b * Op::shared_secret_size, ct + b * Op::ciphertext_size, dk + b * Op::secret_key_size,
               work + b * Op::workspace_size, smem);
}

template <class Keygen, class Encaps, class Decaps>
void run(mlkem::ParamSet ps, const char* variant, unsigned n) {
  using mlkem::gpu::Buffer;
  auto bytes = [](const Buffer& b) { return reinterpret_cast<uint8_t*>(b.get()); };
  auto sync = [] { mlkem::gpu::check(cudaDeviceSynchronize(), "kernel"); };
  Buffer ek(Keygen::public_key_size / 8 * n), dk(Keygen::secret_key_size / 8 * n), ct(Encaps::ciphertext_size / 8 * n);
  Buffer ss(4 * n), ss2(4 * n);

  auto* work = make_workspace<Keygen>(n);
  auto* entropy = get_entropy<Keygen>(n);
  auto t = bench::time([&] { keygen_kernel<Keygen><<<n, Keygen::BlockDim>>>(bytes(ek), bytes(dk), work, entropy), sync(); });
  bench::row("cupqc", variant, ps, "keygen", n, t);
  destroy_workspace(work), release_entropy(entropy);

  work = make_workspace<Encaps>(n), entropy = get_entropy<Encaps>(n);
  t = bench::time([&] { encaps_kernel<Encaps><<<n, Encaps::BlockDim>>>(bytes(ct), bytes(ss), bytes(ek), work, entropy), sync(); });
  bench::row("cupqc", variant, ps, "encaps", n, t);
  destroy_workspace(work), release_entropy(entropy);

  work = make_workspace<Decaps>(n);
  t = bench::time([&] { decaps_kernel<Decaps><<<n, Decaps::BlockDim>>>(bytes(ss2), bytes(ct), bytes(dk), work), sync(); });
  bench::row("cupqc", variant, ps, "decaps", n, t);
  destroy_workspace(work);

  std::vector<mlkem::u64> a(4 * n), b(4 * n);
  ss.download(a.data()), ss2.download(b.data());
  if (a != b) throw std::runtime_error("cuPQC shared secrets differ");
}

template <unsigned Dim, class Set>
void sweep(mlkem::ParamSet ps, const char* variant, Set, unsigned max_batch) {
  using K = decltype(Set() + Function<function::Keygen>() + Block() + BlockDim<Dim>());
  using E = decltype(Set() + Function<function::Encaps>() + Block() + BlockDim<Dim>());
  using D = decltype(Set() + Function<function::Decaps>() + Block() + BlockDim<Dim>());
  for (unsigned n : {1, 64, 1024, 4096, 16384, 65536, 262144}) {
    if (n <= max_batch) run<K, E, D>(ps, variant, n);
  }
}

// cuPQC lets the caller choose how many threads share one operation. 128 is its default.
template <class Set>
void sweep_all(mlkem::ParamSet ps, Set set, unsigned max_batch) {
  sweep<32>(ps, "32 threads", set, max_batch);
  sweep<64>(ps, "64 threads", set, max_batch);
  sweep<128>(ps, "default", set, max_batch);
  sweep<256>(ps, "256 threads", set, max_batch);
}

int main(int argc, char** argv) try {
  const unsigned max_batch = argc > 1 ? unsigned(std::stoul(argv[1])) : 65536;
  bench::header();
  sweep_all(mlkem::ParamSet::k512, ML_KEM_512(), max_batch);
  sweep_all(mlkem::ParamSet::k768, ML_KEM_768(), max_batch);
  sweep_all(mlkem::ParamSet::k1024, ML_KEM_1024(), max_batch);
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
