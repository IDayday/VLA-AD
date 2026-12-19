from pathlib import Path
import hashlib, json, math

p = Path(__file__).resolve().parent


def read(k):
    return json.loads((p / (k + ".json")).read_text())


assert __debug__
for line in (p / "files.sha256").read_text().splitlines():
    s, k = line.split("  ", 1)
    assert hashlib.sha256((p / k).read_bytes()).hexdigest() == s
a = read("summary")
tr = read("training")
assert len(tr) == 8
for seed in (19, 37):
    rows = [x for x in tr.values() if x["config"]["seed"] == seed]
    assert len({x["config"]["trunk"] for x in rows}) == 1
    for x in rows:
        assert [q["step"] for q in x["epochs"]] == [j * 665 for j in range(1, 6)]
        assert len(bytes.fromhex(x["weights"])) == 32
for e in (1, 5):
    ci = read(f"e{e}-paired-natural")
    for k, metric in [
        ("PDMS", "PDMS"),
        ("F", "F"),
        ("coverage", "0-64-classes"),
        ("candidate_F", "0-64-F"),
        ("both", "both_correct"),
        ("stable", "stable_pair"),
    ]:
        estimates = [
            a[f"e{e}-s{seed}"]["D0"][k] - a[f"e{e}-s{seed}"]["B"][k]
            for seed in (19, 37)
        ]
        assert math.isclose(sum(estimates) / 2, ci[metric]["estimate"], abs_tol=1e-9)
    for name in tr:
        arm, seed = name.split("-")
        z = read("sensitivity")[f"e{e}-{name}"]["2-0"]
        assert (
            z["threshold"]["1.0"]["pair"]["both_correct"]
            == a[f"e{e}-s{seed}"][arm]["both"]
        )
        assert z["threshold"]["1.0"]["change"] == 0
        for curve in z["distinct"].values():
            assert sorted(curve) == curve and len(curve) == 7
        if e == 1 and seed == "19":
            continue
        report = read(f"e{e}-s{seed}-{arm}")["2-0"]
        assert report["control"]["paired"]["frames"] == 201
        assert abs(report["solo"]["PDMS"] - a[f"e{e}-s{seed}"][arm]["PDMS"]) < 1.0e-9
g = read("guidance")
assert all(len(x) == 16 for x in g["layers"].values())
for layer in g["layers"].values():
    assert layer["0"]["control"]["paired"]["both_correct"] == 0
for env in read("environment").values():
    assert env["2"]["all"]["pairs"] == 184
    assert env["1"]["all"]["pairs"] == 218
print("PASS | 8 epoch-5 runs | 2 seeds paired | 16 guidance arms | 402 matched pairs")
