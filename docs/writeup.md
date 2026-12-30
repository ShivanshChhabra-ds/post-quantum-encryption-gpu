# How it works

## One thread per key exchange

There are two ways to put ML-KEM on a GPU. You can split one operation over many threads, which cuts the
latency of that operation, or give each thread its own. This code does the second. Every thread runs the
same function the CPU runs, there is no communication between threads, and a batch of 10,000 is 10,000
threads. The cost is latency: a batch of one is slow.

It works because the working set is small. ML-KEM-768 needs a 3 x 3 matrix of polynomials, 4.6 KB in
total, but the matrix is only ever read one entry at a time. So each entry is generated, multiplied into
a running sum and thrown away. On sm_89 the compiler reports 3.2 to 5.7 KB of stack per thread for
ML-KEM-768, depending on the operation.

Decapsulation has to encrypt the message again and compare the result with the ciphertext it received.
The encryption writes its output through a small interface, and for decapsulation that interface compares
each word instead of storing it. The second ciphertext never exists in memory.

## Working in 64-bit words

Keys, ciphertexts and seeds in ML-KEM are all multiples of 32 bytes. Nothing here touches single bytes:
SHA-3 absorbs 64-bit words, and coefficients are packed straight into them.

Keccak, the permutation inside SHA-3, has a state of 25 words. If any index into that array is unknown at
compile time, the compiler has to keep it in memory. Message lengths are therefore template arguments and
the loops over the state are fully unrolled, which leaves every index constant and lets the state live in
registers.

## Fewer reductions in the NTT

Coefficients are integers mod q = 3329 and are stored in 16 bits. The simple version of the transform
reduces after every addition. That isn't needed. In the forward transform a value grows by at most q in
each of the seven layers, so it stays below 8q = 26632. In the inverse transform sums double each layer,
and one extra reduction in the fifth layer keeps them inside 16 bits. Matrix products are summed in
32 bits and reduced once per row.

Reduction is Barrett's method with the constant floor(2^32 / q). The quotient estimate is never more than
one too small, for any 32-bit input, so a single conditional subtraction finishes it.

## The leak that wasn't in the source

Code that handles secrets must not branch on them, because the time taken would reveal them. The source
here has no such branch. The compiled program did.

The last step of decapsulation picks between the real secret and a fake one:

```cpp
const u64 mask = 0 - ((diff | (0 - diff)) >> 63);
out = real ^ (mask & (real ^ fake));
```

Clang 18 at -O3 works out that `mask` is either zero or all ones, and turns the line into a branch. An
attacker who can time that branch learns whether a forged ciphertext was accepted, which is what the
fake secret is there to hide.

`tests/test_constant_time.cpp` found it. It marks the secrets as uninitialised memory and runs the program
under Valgrind, which complains about any branch or index that depends on them (Adam Langley's ctgrind
idea). The first repair moved the problem: with the optimiser blocked in one place, Clang put a branch on
a message bit during encryption, at every optimisation level from -O1 up. The repair that worked hides the
single secret bit from the optimiser before the mask is built, in `hide()` in `common.hpp`. The test now
passes for GCC 13 and Clang 18 at -O1, -O2 and -O3. A new compiler could bring the leak back, so the test
has to be run again for each one.

A related trap is division. On many CPUs it takes longer for some values than others, and ML-KEM divides
secret values by q when it compresses them. That was the KyberSlash attack. `compress` multiplies and
shifts instead, and the tests compare it with exact division for every input.

This covers the CPU build only. Nobody has checked the GPU machine code this way.

## Memory layout

`packed` keeps each key in one piece, the way it arrives over a network. `interleaved` stores word 0 of
every item, then word 1 of every item, so neighbouring threads read neighbouring addresses. Interleaving
is the usual advice for GPUs. But here each input word is read only a few times and most of the work is
hashing in registers, so the gain is small. For ML-KEM-768 at 65,536 items on an RTX 4050 Laptop GPU,
interleaving was between 3% slower and 15% faster over two runs.

## What the benchmark measures

- Each point is the median of at least five runs, after a warm-up run.
- `packed` and `interleaved` time the kernel with data already on the GPU. `packed+copy` includes moving
  everything over PCIe.
- The CPU comparison should be liboqs, which has hand-written AVX2 code. The C++ in this repository is
  plain scalar code and about 2 to 6 times slower than liboqs on the machine it was written on, so a
  speedup quoted against it would be flattering.
- The chart of time per stage times each stage alone and multiplies by how often it runs. That ignores
  memory traffic between stages, so it's an estimate.

On one CPU core, that estimate puts roughly 60 to 75% of ML-KEM-768 in hashing and sampling and most of
the rest in the NTT.

On the RTX 4050 the picture changes. The same estimate gives multiply-and-add the largest share, 44 to
47%, against 20 to 32% for sampling the matrix. That's probably too high. The separate stages add up to
321 ns for a key generation, and the real one takes 219 ns per item in a full batch, so some of what the
stage kernels measure disappears when the compiler sees the whole operation. Multiply-and-add is still the
first place to look for more speed.

Copying costs more than computing. With PCIe transfers included, ML-KEM-768 key generation drops from
4.1 to 1.5 million per second at 65,536 items.
