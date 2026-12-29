// 1000 clients agree on a secret with a server, with all of the ML-KEM work done on the GPU.
#include <sys/random.h>

#include <iostream>
#include <vector>

#include "mlkem/gpu.hpp"

using namespace mlkem;
using P = MlKem768;

std::vector<u64> random_words(std::size_t words) {  // from the operating system
  std::vector<u64> v(words);
  auto* p = reinterpret_cast<char*>(v.data());
  for (std::size_t done = 0; done < 8 * words;) {
    const ssize_t got = getrandom(p + done, 8 * words - done, 0);
    if (got <= 0) throw std::runtime_error("getrandom failed");
    done += std::size_t(got);
  }
  return v;
}

int main() try {
  constexpr std::size_t n = 1000;
  constexpr auto set = ParamSet::k768;
  constexpr auto layout = gpu::Layout::packed;
  gpu::Buffer d(4 * n), z(4 * n), m(4 * n), ek(P::ek_words * n), dk(P::dk_words * n), ct(P::ct_words * n);
  gpu::Buffer client(4 * n), server(4 * n);
  d.upload(random_words(4 * n).data());
  z.upload(random_words(4 * n).data());
  m.upload(random_words(4 * n).data());

  gpu::keygen(set, layout, n, d.get(), z.get(), ek.get(), dk.get());      // server makes a key pair per client
  gpu::encaps(set, layout, n, ek.get(), m.get(), ct.get(), client.get());  // client: secret + ciphertext
  gpu::decaps(set, layout, n, dk.get(), ct.get(), server.get());           // server: recovers the secret

  std::vector<u64> a(4 * n), b(4 * n);
  client.download(a.data());
  server.download(b.data());
  std::cout << (a == b ? "all 1000 secrets match\n" : "MISMATCH\n");
  return a != b;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
