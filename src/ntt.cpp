#include "mlkem/ntt.hpp"

// Your code goes here. docs/01-ntt.md walks through it in order.
// These stubs compile, and every test fails until you replace them.

namespace mlkem {

std::uint16_t reduce(std::uint32_t /*x*/) {
  return 0;  // TODO step 1
}

void ntt(Poly& /*f*/) {
  // TODO step 3
}

void inverse_ntt(Poly& /*f*/) {
  // TODO step 4
}

Poly multiply_ntts(const Poly& /*f*/, const Poly& /*g*/) {
  return {};  // TODO step 5
}

}  // namespace mlkem
