"""Flatten the NIST JSON files into tests/vectors/kat.txt: one case per line, fields separated by
spaces: parameter set, function, inputs, expected outputs."""
import json
import pathlib

V = pathlib.Path(__file__).resolve().parent / "vectors"
FIELDS = {
    "keyGen": (("d", "z"), ("ek", "dk")),
    "encapsulation": (("ek", "m"), ("c", "k")),
    "decapsulation": (("dk", "c"), ("k",)),
    "encapsulationKeyCheck": (("ek",), ("testPassed",)),
    "decapsulationKeyCheck": (("dk",), ("testPassed",)),
}
lines = []
for mode in ("keyGen", "encapDecap"):
    prompt = json.loads((V / f"{mode}-prompt.json").read_text())
    expected = json.loads((V / f"{mode}-expectedResults.json").read_text())
    want = {t["tcId"]: t for g in expected["testGroups"] for t in g["tests"]}
    for g in prompt["testGroups"]:
        fn = g.get("function", "keyGen")
        for t in g["tests"]:
            ins, outs = FIELDS[fn]
            row = [g["parameterSet"], fn] + [t[f] for f in ins] + [str(want[t["tcId"]][f]) for f in outs]
            lines.append(" ".join(row))
(V / "kat.txt").write_text("\n".join(lines) + "\n")
print(f"wrote {len(lines)} cases")
