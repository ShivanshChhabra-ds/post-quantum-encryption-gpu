// Batch ML-KEM on an NVIDIA GPU. All pointers are device pointers. Calls return once the kernel is
// queued on `stream`; synchronise before reading the results.
#pragma once
#include <cuda_runtime.h>

#include "mlkem/dispatch.hpp"

namespace mlkem::gpu {

enum class Layout {
  packed,       // item i is contiguous, as it would arrive from the network
  interleaved,  // word w of all items is contiguous: word w of item i is at [w * n + i]
};

void keygen(ParamSet ps, Layout layout, std::size_t n, const u64* d, const u64* z, u64* ek, u64* dk,
            cudaStream_t stream = 0);
void encaps(ParamSet ps, Layout layout, std::size_t n, const u64* ek, const u64* m, u64* ct, u64* ss,
            cudaStream_t stream = 0);
void decaps(ParamSet ps, Layout layout, std::size_t n, const u64* dk, const u64* ct, u64* ss,
            cudaStream_t stream = 0);

void check(cudaError_t e, const char* what);  // throws std::runtime_error

// Device memory that frees itself.
class Buffer {
 public:
  explicit Buffer(std::size_t words);
  ~Buffer() { cudaFree(p_); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  u64* get() const { return p_; }
  void upload(const u64* host);
  void download(u64* host) const;

 private:
  u64* p_ = nullptr;
  std::size_t words_;
};

}  // namespace mlkem::gpu
