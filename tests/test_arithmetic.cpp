// Exhaustive checks of the reductions and rounding, and the NTT against the Python reference.
#include <cstdlib>
#include <fstream>
#include <iostream>

#include "mlkem/encode.hpp"
#include "mlkem/ntt.hpp"

using namespace mlkem;

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::cerr << __FILE__ << ':' << __LINE__ << ": failed: " #cond "\n";  \
      std::exit(1);                                                         \
    }                                                                       \
  } while (0)

template <int D>
void check_compression() {
  for (u32 x = 0; x < kQ; ++x) {
    CHECK(compress<D>(x) == (((u64(x) << (D + 1)) + kQ) / (2 * kQ)) % (1u << D));
  }
  for (u32 y = 0; y < (1u << D); ++y) {
    CHECK(decompress<D>(y) < kQ);
    CHECK(compress<D>(decompress<D>(y)) == y);
  }
}

template <int D>
void check_packing() {
  u32 v[kN];
  u64 w[4 * D];
  for (int i = 0; i < kN; ++i) v[i] = (u32(i) * 2654435761u) >> (32 - D);
  pack<D>(View{w}, [&](int i) { return u64(v[i]); });
  const u8* bytes = reinterpret_cast<const u8*>(w);
  for (int bit = 0; bit < kN * D; ++bit) CHECK(((bytes[bit / 8] >> (bit % 8)) & 1) == ((v[bit / D] >> (bit % D)) & 1));
  unpack<D>(ConstView{w}, [&](int i, u32 got) { CHECK(got == v[i]); });
}

void read(std::istream& in, Poly& p) {
  for (auto& c : p.c) CHECK(in >> c);
}

bool same(const Poly& a, const Poly& b) {
  for (int i = 0; i < kN; ++i) {
    if (a.c[i] != b.c[i]) return false;
  }
  return true;
}

int main(int argc, char** argv) {
  CHECK(argc == 2);
  for (u32 x = 0; x < 2 * kQ; ++x) CHECK(subtract_q_once(x) == x % kQ);
  for (u32 x = 0; x < (1u << 27); ++x) CHECK(reduce(x) == x % kQ);   // everything the code produces
  for (u64 x = 1u << 27; x < (u64(1) << 32); x += 4093) CHECK(reduce(u32(x)) == u32(x) % kQ);
  CHECK(reduce(0xffffffffu) == 0xffffffffu % kQ);

  check_compression<1>();
  check_compression<4>();
  check_compression<5>();
  check_compression<10>();
  check_compression<11>();
  check_packing<1>();
  check_packing<4>();
  check_packing<5>();
  check_packing<6>();
  check_packing<10>();
  check_packing<11>();
  check_packing<12>();

  std::ifstream in(argv[1]);
  for (int n = 0; n < 16; ++n) {
    Poly a, b, a_hat, b_hat, product;
    read(in, a), read(in, b), read(in, a_hat), read(in, b_hat), read(in, product);
    ntt(a), ntt(b);
    CHECK(same(a, a_hat) && same(b, b_hat));
    Accumulator acc;
    clear(acc);
    multiply_add(acc, a, b);
    Poly p;
    reduce_into(p, acc);
    inverse_ntt(p);
    CHECK(same(p, product));
  }
  std::cout << "arithmetic checks passed\n";
}
