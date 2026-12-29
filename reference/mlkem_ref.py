"""Plain Python ML-KEM (FIPS 203), written to be read next to the standard.

This is the answer key for the C++ and CUDA code. It is slow, it is not constant time,
and it must never protect real data. Algorithm numbers refer to FIPS 203.
"""
import hashlib

N, Q = 256, 3329
PARAMS = {  # name: (k, eta1, eta2, du, dv)
    "ML-KEM-512": (2, 3, 2, 10, 4),
    "ML-KEM-768": (3, 2, 2, 10, 4),
    "ML-KEM-1024": (4, 2, 2, 11, 5),
}


def bitrev7(i):
    return int(f"{i:07b}"[::-1], 2)


ZETAS = [pow(17, bitrev7(i), Q) for i in range(128)]
GAMMAS = [pow(17, 2 * bitrev7(i) + 1, Q) for i in range(128)]


# ---- hashing -------------------------------------------------------------
def G(x):
    h = hashlib.sha3_512(x).digest()
    return h[:32], h[32:]


def H(x):
    return hashlib.sha3_256(x).digest()


def J(x):
    return hashlib.shake_256(x).digest(32)


def prf(eta, s, b):
    return hashlib.shake_256(s + bytes([b])).digest(64 * eta)


# ---- bits, bytes, compression (Algorithms 3 to 6) ------------------------
def byte_encode(d, f):
    x = 0
    for i, c in enumerate(f):
        x |= c << (d * i)
    return x.to_bytes(32 * d, "little")


def byte_decode(d, b):
    x = int.from_bytes(b, "little")
    m = Q if d == 12 else 1 << d
    return [((x >> (d * i)) & ((1 << d) - 1)) % m for i in range(N)]


def compress(d, f):
    return [(((c << (d + 1)) + Q) // (2 * Q)) % (1 << d) for c in f]


def decompress(d, f):
    return [(2 * c * Q + (1 << d)) >> (d + 1) for c in f]


# ---- sampling (Algorithms 7 and 8) ---------------------------------------
def sample_ntt(seed):
    buf = hashlib.shake_128(seed).digest(168 * 20)  # far more than is ever needed in practice
    out, i = [], 0
    while len(out) < N:
        b0, b1, b2 = buf[i], buf[i + 1], buf[i + 2]
        i += 3
        d1, d2 = b0 + 256 * (b1 % 16), b1 // 16 + 16 * b2
        if d1 < Q:
            out.append(d1)
        if d2 < Q and len(out) < N:
            out.append(d2)
    return out


def sample_cbd(eta, b):
    x = int.from_bytes(b, "little")
    mask = (1 << eta) - 1
    return [(((x >> (2 * eta * i)) & mask).bit_count()
             - ((x >> (2 * eta * i + eta)) & mask).bit_count()) % Q for i in range(N)]


# ---- number theoretic transform (Algorithms 9 to 12) ---------------------
def ntt(f):
    f, i, length = list(f), 1, 128
    while length >= 2:
        for start in range(0, N, 2 * length):
            z = ZETAS[i]
            i += 1
            for j in range(start, start + length):
                t = z * f[j + length] % Q
                f[j + length] = (f[j] - t) % Q
                f[j] = (f[j] + t) % Q
        length //= 2
    return f


def inverse_ntt(f):
    f, i, length = list(f), 127, 2
    while length <= 128:
        for start in range(0, N, 2 * length):
            z = ZETAS[i]
            i -= 1
            for j in range(start, start + length):
                t = f[j]
                f[j] = (t + f[j + length]) % Q
                f[j + length] = z * (f[j + length] - t) % Q
        length *= 2
    return [c * 3303 % Q for c in f]  # 3303 = 128^-1 mod Q


def multiply_ntts(f, g):
    h = []
    for i in range(128):
        a0, a1, b0, b1 = f[2 * i], f[2 * i + 1], g[2 * i], g[2 * i + 1]
        h += [(a0 * b0 + a1 * b1 * GAMMAS[i]) % Q, (a0 * b1 + a1 * b0) % Q]
    return h


def add(f, g):
    return [(a + b) % Q for a, b in zip(f, g)]


def sub(f, g):
    return [(a - b) % Q for a, b in zip(f, g)]


def dot(u, v):
    acc = [0] * N
    for a, b in zip(u, v):
        acc = add(acc, multiply_ntts(a, b))
    return acc


# ---- K-PKE (Algorithms 13 to 15) -----------------------------------------
def pke_keygen(ps, d):
    k, eta1, *_ = PARAMS[ps]
    rho, sigma = G(d + bytes([k]))
    A = [[sample_ntt(rho + bytes([j, i])) for j in range(k)] for i in range(k)]
    s = [ntt(sample_cbd(eta1, prf(eta1, sigma, i))) for i in range(k)]
    e = [ntt(sample_cbd(eta1, prf(eta1, sigma, k + i))) for i in range(k)]
    t = [add(dot(A[i], s), e[i]) for i in range(k)]
    return b"".join(byte_encode(12, p) for p in t) + rho, b"".join(byte_encode(12, p) for p in s)


def pke_encrypt(ps, ek, m, r):
    k, eta1, eta2, du, dv = PARAMS[ps]
    t = [byte_decode(12, ek[384 * i:384 * (i + 1)]) for i in range(k)]
    rho = ek[384 * k:]
    A = [[sample_ntt(rho + bytes([j, i])) for j in range(k)] for i in range(k)]
    y = [ntt(sample_cbd(eta1, prf(eta1, r, i))) for i in range(k)]
    e1 = [sample_cbd(eta2, prf(eta2, r, k + i)) for i in range(k)]
    e2 = sample_cbd(eta2, prf(eta2, r, 2 * k))
    u = [add(inverse_ntt(dot([A[j][i] for j in range(k)], y)), e1[i]) for i in range(k)]
    mu = decompress(1, byte_decode(1, m))
    v = add(add(inverse_ntt(dot(t, y)), e2), mu)
    return b"".join(byte_encode(du, compress(du, p)) for p in u) + byte_encode(dv, compress(dv, v))


def pke_decrypt(ps, dk, c):
    k, _, _, du, dv = PARAMS[ps]
    n = 32 * du
    u = [decompress(du, byte_decode(du, c[n * i:n * (i + 1)])) for i in range(k)]
    v = decompress(dv, byte_decode(dv, c[n * k:]))
    s = [byte_decode(12, dk[384 * i:384 * (i + 1)]) for i in range(k)]
    return byte_encode(1, compress(1, sub(v, inverse_ntt(dot(s, [ntt(p) for p in u])))))


# ---- ML-KEM (Algorithms 16 to 18, and the input checks of section 7) ------
def keygen(ps, d, z):
    ek, dk = pke_keygen(ps, d)
    return ek, dk + ek + H(ek) + z


def encaps(ps, ek, m):
    K, r = G(m + H(ek))
    return K, pke_encrypt(ps, ek, m, r)


def decaps(ps, dk, c):
    k = PARAMS[ps][0]
    dk_pke, ek, h, z = dk[:384 * k], dk[384 * k:768 * k + 32], dk[768 * k + 32:768 * k + 64], dk[768 * k + 64:]
    m = pke_decrypt(ps, dk_pke, c)
    K, r = G(m + h)
    return K if pke_encrypt(ps, ek, m, r) == c else J(z + c)


def check_ek(ps, ek):
    k = PARAMS[ps][0]
    return len(ek) == 384 * k + 32 and all(
        byte_encode(12, byte_decode(12, ek[384 * i:384 * (i + 1)])) == ek[384 * i:384 * (i + 1)] for i in range(k))


def check_dk(ps, dk):
    k = PARAMS[ps][0]
    return len(dk) == 768 * k + 96 and H(dk[384 * k:768 * k + 32]) == dk[768 * k + 32:768 * k + 64]
