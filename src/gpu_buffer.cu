#include <stdexcept>
#include <string>

#include "mlkem/gpu.hpp"

namespace mlkem::gpu {

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

Buffer::Buffer(std::size_t words) : words_(words) {
  check(cudaMalloc(&p_, words * sizeof(u64)), "cudaMalloc");
}
void Buffer::upload(const u64* host) {
  check(cudaMemcpy(p_, host, words_ * sizeof(u64), cudaMemcpyHostToDevice), "upload");
}
void Buffer::download(u64* host) const {
  check(cudaMemcpy(host, p_, words_ * sizeof(u64), cudaMemcpyDeviceToHost), "download");
}

}  // namespace mlkem::gpu
