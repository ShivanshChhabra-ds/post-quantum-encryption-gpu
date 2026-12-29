// Turns a parameter set chosen at run time into a template argument.
#pragma once
#include <stdexcept>
#include <string>

#include "mlkem/common.hpp"

namespace mlkem {

enum class ParamSet { k512 = 512, k768 = 768, k1024 = 1024 };

template <class Fn>
decltype(auto) dispatch(ParamSet ps, Fn&& fn) {
  switch (ps) {
    case ParamSet::k512: return fn(MlKem512{});
    case ParamSet::k768: return fn(MlKem768{});
    case ParamSet::k1024: return fn(MlKem1024{});
  }
  throw std::invalid_argument("unknown ML-KEM parameter set");
}

inline ParamSet parse_param_set(const std::string& name) {
  if (name == "512" || name == "ML-KEM-512") return ParamSet::k512;
  if (name == "768" || name == "ML-KEM-768") return ParamSet::k768;
  if (name == "1024" || name == "ML-KEM-1024") return ParamSet::k1024;
  throw std::invalid_argument("unknown ML-KEM parameter set: " + name);
}

}  // namespace mlkem
