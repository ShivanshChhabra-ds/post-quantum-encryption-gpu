// Reads tests/vectors/kat.txt.
#pragma once
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mlkem/dispatch.hpp"

struct Kat {
  mlkem::ParamSet ps;
  std::string function;
  std::vector<std::string> fields;
};

inline std::vector<Kat> load_kats(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::vector<Kat> out;
  for (std::string line; std::getline(in, line);) {
    std::istringstream row(line);
    std::string ps, field;
    Kat k;
    row >> ps >> k.function;
    k.ps = mlkem::parse_param_set(ps);
    while (row >> field) k.fields.push_back(field);
    out.push_back(k);
  }
  return out;
}

inline std::vector<mlkem::u64> from_hex(const std::string& s) {
  if (s.size() % 16 != 0) throw std::runtime_error("field is not a whole number of 64-bit words");
  std::vector<mlkem::u64> w(s.size() / 16);
  for (std::size_t i = 0; i < s.size() / 2; ++i) {
    w[i / 8] |= mlkem::u64(std::stoul(s.substr(2 * i, 2), nullptr, 16)) << (8 * (i % 8));
  }
  return w;
}
