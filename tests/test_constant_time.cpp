// Run under Valgrind. Secrets are marked as uninitialised, so Memcheck reports every branch and every
// memory index that depends on one. This is the ctgrind technique. It checks the compiled CPU code.
#include <valgrind/memcheck.h>
#define MLKEM_DECLASSIFY(ptr, len) VALGRIND_MAKE_MEM_DEFINED(ptr, len)

#include <iostream>
#include <vector>

#include "mlkem/dispatch.hpp"
#include "mlkem/kem.hpp"

using namespace mlkem;

template <class P>
void run() {
  std::vector<u64> d(4, 1), z(4, 2), m(4, 3), ek(P::ek_words), dk(P::dk_words), ct(P::ct_words), ss(4), ss2(4);
  auto secret = [](std::vector<u64>& v, std::size_t words) { VALGRIND_MAKE_MEM_UNDEFINED(v.data(), 8 * words); };
  auto open = [](std::vector<u64>& v) { VALGRIND_MAKE_MEM_DEFINED(v.data(), 8 * v.size()); };

  secret(d, 4), secret(z, 4);
  keygen<P>(ConstView{d.data()}, ConstView{z.data()}, View{ek.data()}, View{dk.data()});
  open(ek), open(dk);

  secret(m, 4);
  encaps<P>(ConstView{ek.data()}, ConstView{m.data()}, View{ct.data()}, View{ss.data()});
  open(ct), open(ss);

  for (int tamper = 0; tamper < 2; ++tamper) {
    ct[5] ^= u64(tamper);
    secret(dk, P::K * P::poly_words);                                                 // s
    VALGRIND_MAKE_MEM_UNDEFINED(dk.data() + P::dk_words - 4, 32);                     // z
    decaps<P>(ConstView{dk.data()}, ConstView{ct.data()}, View{ss2.data()});
    open(dk), open(ss2);
    if ((ss == ss2) == bool(tamper)) {
      std::cerr << "wrong shared secret\n";
      std::exit(1);
    }
  }
}

int main() {
  if (!RUNNING_ON_VALGRIND) std::cerr << "note: this only checks timing when run under valgrind\n";
  run<MlKem512>();
  run<MlKem768>();
  run<MlKem1024>();
  std::cout << "no secret-dependent branches or indices reported means the test passed\n";
}
