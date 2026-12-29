"""Write tests/vectors/ntt.txt from the reference. Each case is five lines of 256 numbers:
a, b, ntt(a), ntt(b), a*b in Z_q[x]/(x^256 + 1). The product is computed by schoolbook, not by NTT."""
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference"))
from mlkem_ref import N, Q, inverse_ntt, multiply_ntts, ntt  # noqa: E402


def schoolbook(a, b):
    c = [0] * N
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            k = i + j
            c[k % N] += x * y if k < N else -x * y
    return [v % Q for v in c]


rng = random.Random(203)
polys = [([1] + [0] * 255, [Q - 1] * N), ([0] * 255 + [1], [0, 1] + [0] * 254), ([Q - 1] * N, [Q - 1] * N)]
polys += [([rng.randrange(Q) for _ in range(N)], [rng.randrange(Q) for _ in range(N)]) for _ in range(13)]
lines = []
for a, b in polys:
    c = schoolbook(a, b)
    assert inverse_ntt(multiply_ntts(ntt(a), ntt(b))) == c
    lines += [a, b, ntt(a), ntt(b), c]
(ROOT / "tests/vectors/ntt.txt").write_text("".join(" ".join(map(str, p)) + "\n" for p in lines))
print(f"wrote {len(polys)} cases")
