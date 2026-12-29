"""Run the Python reference against every NIST ACVP case in tests/vectors."""
import json
import pathlib
import sys
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference"))
import mlkem_ref as ref  # noqa: E402

V = ROOT / "tests" / "vectors"


def cases(mode):
    prompt = json.loads((V / f"{mode}-prompt.json").read_text())
    expected = json.loads((V / f"{mode}-expectedResults.json").read_text())
    want = {t["tcId"]: t for g in expected["testGroups"] for t in g["tests"]}
    for g in prompt["testGroups"]:
        for t in g["tests"]:
            yield g["parameterSet"], g.get("function", "keyGen"), t, want[t["tcId"]]


def run(ps, fn, t, w):
    b = lambda name, src=t: bytes.fromhex(src[name])  # noqa: E731
    if fn == "keyGen":
        return ref.keygen(ps, b("d"), b("z")) == (b("ek", w), b("dk", w))
    if fn == "encapsulation":
        return ref.encaps(ps, b("ek"), b("m")) == (b("k", w), b("c", w))
    if fn == "decapsulation":
        return ref.decaps(ps, b("dk"), b("c")) == b("k", w)
    if fn == "encapsulationKeyCheck":
        return ref.check_ek(ps, b("ek")) == w["testPassed"]
    if fn == "decapsulationKeyCheck":
        return ref.check_dk(ps, b("dk")) == w["testPassed"]
    raise ValueError(fn)


ok, bad = Counter(), Counter()
for mode in ("keyGen", "encapDecap"):
    for ps, fn, t, w in cases(mode):
        (ok if run(ps, fn, t, w) else bad)[f"{ps} {fn}"] += 1
for name in sorted(set(ok) | set(bad)):
    print(f"{name:36s} {ok[name]:3d} passed {bad[name]:3d} failed")
print(f"total: {sum(ok.values())} passed, {sum(bad.values())} failed")
sys.exit(bool(bad))
