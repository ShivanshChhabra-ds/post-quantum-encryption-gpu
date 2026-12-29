// Every NIST ACVP case, run through the C++ code on the CPU.
#include <iostream>
#include <map>

#include "kat.hpp"
#include "mlkem/kem.hpp"

using namespace mlkem;
using Words = std::vector<u64>;

template <class P>
bool run(const Kat& t) {
  std::vector<Words> in;
  const bool is_check = t.function.find("Check") != std::string::npos;
  for (const auto& f : t.fields) {
    if (f != "True" && f != "False") in.push_back(from_hex(f));
  }
  auto cv = [&](int i) { return ConstView{in[i].data()}; };
  if (is_check) {
    const bool want = t.fields.back() == "True";
    const bool dk = t.function == "decapsulationKeyCheck";
    if (in[0].size() != std::size_t(dk ? P::dk_words : P::ek_words)) return !want;
    return (dk ? check_dk<P>(cv(0)) : check_ek<P>(cv(0))) == want;
  }
  if (t.function == "keyGen") {
    Words ek(P::ek_words), dk(P::dk_words);
    keygen<P>(cv(0), cv(1), View{ek.data()}, View{dk.data()});
    return ek == in[2] && dk == in[3];
  }
  if (t.function == "encapsulation") {
    Words ct(P::ct_words), ss(4);
    encaps<P>(cv(0), cv(1), View{ct.data()}, View{ss.data()});
    return ct == in[2] && ss == in[3];
  }
  Words ss(4);
  decaps<P>(cv(0), cv(1), View{ss.data()});
  return ss == in[2];
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  std::map<std::string, int> passed;
  int bad = 0, total = 0;
  for (const auto& t : load_kats(argv[1])) {
    const bool ok = dispatch(t.ps, [&](auto p) { return run<decltype(p)>(t); });
    ++total;
    bad += !ok;
    passed[t.function] += ok;
  }
  for (const auto& [name, n] : passed) std::cout << name << ": " << n << " passed\n";
  std::cout << "total: " << total - bad << " of " << total << " passed\n";
  return bad != 0 || total != 240;
}
