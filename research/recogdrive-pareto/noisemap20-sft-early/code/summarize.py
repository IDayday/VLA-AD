"""Gather actual first/fifth-epoch evaluations and private intervention aggregates."""
import numpy as np
import sys, os, json, hashlib
from pathlib import Path
from compare import compare, per_log, intervals

p = Path(os.environ["P1"])
d = Path(os.environ["EXPORT"])
d.mkdir(parents=True, exist_ok=True)


def save(k, v):
    (d / (k + ".json")).write_text(
        json.dumps(v, separators=(",", ":"), allow_nan=False) + "\n"
    )


def load(f):
    return json.loads(f.read_text())


def folder(name, e):
    if e == 1 and name in ("B-19", "D0-19"):
        return p / "epoch1" / name.split("-")[0]
    return p / f"curves/{e}/{name}"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def paired_average(e, turn):
    # Training seeds are paired within each source log before resampling logs.
    diffs = {}
    for seed in [19, 37]:
        ids, D = per_log(folder(f"D0-{seed}", e), turn)
        rows, B = per_log(folder(f"B-{seed}", e), turn)
        np.testing.assert_array_equal(ids, rows)
        for metric in B:
            if metric.startswith("1-"):
                continue
            for g, x in B[metric].items():
                pair = diffs.setdefault(metric, {}).setdefault(g, [])
                pair.append(D[metric][g] - x)
    assert all(len(v) == 2 for x in diffs.values() for v in x.values())
    return intervals(
        {k: {g: np.mean(v) for g, v in data.items()} for k, data in diffs.items()}
    )


result = {}
training = {}
for e in [1, 5]:
    for seed, arms in [(19, ["A", "B", "C", "D0", "D10", "neg"]), (37, ["B", "D0"])]:
        setup = {a: folder(f"{a}-{seed}", e) for a in arms}
        setup.update(IL=p / "mini-control/IL")
        label = f"e{e}-s{seed}"
        result[label] = {}
        for name, place in setup.items():
            run = f"{name}-{seed}"
            a = load(place / "report.json")
            q = a["2-0"]
            result[label][name] = dict(
                PDMS=q["solo"]["PDMS"],
                F=q["solo"]["F"],
                coverage=q["coverage"]["0-64"]["classes"],
                candidate_F=q["coverage"]["0-64"]["F"],
                both=q["control"]["paired"]["both_correct"],
                stable=q["control"]["paired"]["stable_pair"],
                perm=q["control"]["paired"]["permutation"],
            )
            if name == "IL":
                continue
            if e == 5 or seed == 37:
                save(f"{label}-{name}", a)
            if e == 5:
                desk = p / "formal" / run
                history = [
                    json.loads(s)
                    for s in (desk / "progress.jsonl").read_text().splitlines()
                ]
                epoch = [
                    r for r in history if r["phase"] == "epoch" and r["epoch"] <= e
                ]
                assert len(epoch) == 5 and epoch[-1]["step"] == 3325
                training[run] = dict(
                    config=load(desk / "config.json"),
                    epochs=epoch,
                    weights=sha(desk / "epoch5.ckpt"),
                )
        if e != 1 or seed != 19:
            for t, k in enumerate(["natural", "turn"]):
                save(f"{label}-{k}", compare(setup, t))
    for t, k in enumerate(["natural", "turn"]):
        save(f"e{e}-paired-{k}", paired_average(e, t))
save("training", training)
(d / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
save("guidance", load(p / "guide1/guidance.json"))
save(
    "environment",
    {s: load(p / f"ordered/{s}.json") for s in ["A-19-0", "B-19-5", "D0-19-5"]},
)
results = {"IL": load(p / "mini-control/IL/sensitivity.json")}
for e in [1, 5]:
    for run in training:
        f = folder(run, e)
        results[f"e{e}-{run}"] = load(f / "sensitivity.json")
save("sensitivity", results)
