// Arithmetic in Z_q[x]/(x^256 + 1), the ring ML-KEM works in (FIPS 203, section 4.3).
#pragma once
#include <array>
#include <cstdint>

namespace mlkem {

inline constexpr int kN = 256;
inline constexpr std::uint32_t kQ = 3329;

// Coefficients are always in [0, q) when they enter or leave a function in this header.
using Poly = std::array<std::uint16_t, kN>;

// x mod q, for any x < q^2. Do it without % or /, and without branching on x.
std::uint16_t reduce(std::uint32_t x);

// Forward transform, in place. Algorithm 9.
void ntt(Poly& f);

// Inverse transform, in place, including the final scaling by 128^-1. Algorithm 10.
void inverse_ntt(Poly& f);

// Product of two transformed polynomials. Algorithms 11 and 12.
Poly multiply_ntts(const Poly& f, const Poly& g);

}  // namespace mlkem
