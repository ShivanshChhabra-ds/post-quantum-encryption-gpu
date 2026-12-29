// Usage: test_ntt <reduce|forward|inverse|multiply|product> <path to ntt.txt>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "mlkem/ntt.hpp"

using namespace mlkem;

namespace {

struct Case {
  Poly a, b, a_hat, b_hat, product;
};

bool read(std::istream& in, Poly& p) {
  for (auto& c : p) {
    if (!(in >> c)) return false;
  }
  return true;
}

std::vector<Case> load(const std::string& path) {
  std::ifstream in(path);
  std::vector<Case> cases;
  Case c;
  while (read(in, c.a) && read(in, c.b) && read(in, c.a_hat) && read(in, c.b_hat) && read(in, c.product)) {
    cases.push_back(c);
  }
  return cases;
}

bool same(const Poly& got, const Poly& want, std::size_t id) {
  for (int i = 0; i < kN; ++i) {
    if (got[i] != want[i]) {
      std::cerr << "case " << id << ", coefficient " << i << ": got " << got[i] << ", want " << want[i] << '\n';
      return false;
    }
  }
  return true;
}

bool test_reduce() {
  for (std::uint32_t x = 0; x < kQ * kQ; ++x) {  // every allowed input
    if (reduce(x) != x % kQ) {
      std::cerr << "reduce(" << x << "): got " << reduce(x) << ", want " << x % kQ << '\n';
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: test_ntt <test> <ntt.txt>\n";
    return 2;
  }
  const std::string test = argv[1];
  if (test == "reduce") return test_reduce() ? 0 : 1;

  const auto cases = load(argv[2]);
  if (cases.size() != 16) {
    std::cerr << "expected 16 cases in " << argv[2] << ", read " << cases.size() << '\n';
    return 2;
  }
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const Case& c = cases[i];
    Poly x = c.a, y = c.b;
    if (test == "forward") {
      ntt(x);
      if (!same(x, c.a_hat, i)) return 1;
    } else if (test == "inverse") {
      x = c.a_hat;
      inverse_ntt(x);
      if (!same(x, c.a, i)) return 1;
    } else if (test == "multiply") {
      Poly p = multiply_ntts(c.a_hat, c.b_hat);
      // The reference inverse is not available here, so compare against the product's transform.
      Poly want = c.product;
      ntt(want);
      if (!same(p, want, i)) return 1;
    } else if (test == "product") {
      ntt(x);
      ntt(y);
      Poly p = multiply_ntts(x, y);
      inverse_ntt(p);
      if (!same(p, c.product, i)) return 1;
    } else {
      std::cerr << "unknown test " << test << '\n';
      return 2;
    }
  }
  return 0;
}
