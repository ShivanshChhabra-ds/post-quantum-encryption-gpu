# Task 1: the number theoretic transform

You'll write four functions in `src/ntt.cpp`. Keep `reference/mlkem_ref.py` open beside
[FIPS 203](https://nvlpubs.nist.gov/nistpubs/fips/nist.fips.203.pdf), section 4.3.

## Why it exists

ML-KEM multiplies polynomials with 256 coefficients, all mod 3329, with x^256 = -1. By hand that
takes 256 x 256 multiplications. The NTT is an FFT that uses integers mod q instead of complex
numbers, so nothing is ever rounded. After transforming both inputs, the product costs only a few
multiplications per coefficient.

An FFT needs a root of unity. Here it is 17, because 17^128 = -1 mod 3329. There is no 512th root of
unity mod 3329, so the transform stops one layer early and leaves 128 pairs instead of 256 single
numbers. That is why `multiply_ntts` works on pairs.

## Steps

Run one test at a time: `ctest --test-dir build -R ntt.reduce --output-on-failure`.

1. **`reduce`**. Write Barrett reduction: estimate x / q by multiplying by a precomputed constant and
   shifting, subtract that many q, then fix up the last step without an `if`. Work out how large the
   intermediate product gets and whether it fits in 32 bits. The test tries every x below q^2.
2. **The table.** Build the 128 values 17^bitrev7(i) mod q at compile time with a `constexpr`
   function. Don't paste the numbers in.
3. **`ntt`**. Seven layers of butterflies, following Algorithm 9.
4. **`inverse_ntt`**. Algorithm 10. Don't forget the factor 3303 at the end. Subtraction can go below
   zero, and the type is unsigned.
5. **`multiply_ntts`**. Algorithms 11 and 12. This needs `ntt` to pass first, because its test uses it.

The last test, `ntt.product`, compares your whole pipeline with schoolbook multiplication.

## Questions to answer before moving on

- Why is there no `if` in `reduce`? What could an attacker learn from one?
- Which layers of the NTT could run in parallel, and what does each layer have to wait for?
- If a GPU runs 10,000 NTTs at once, should coefficient 0 of every polynomial sit together in memory,
  or should each polynomial stay in one piece?

The last question decides the layout of the CUDA version.
