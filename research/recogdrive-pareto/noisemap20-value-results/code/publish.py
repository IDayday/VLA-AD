"""Whitelist aggregates. Nothing here writes to the private training tree."""
import os, shutil, sys, csv, json, datetime
from stats20 import *

parent = Path(__file__).resolve().parent.parent
out = parent / "data"
out.mkdir(exist_ok=True)
src = P1 / "attribution/e50"
prev = parent.parent / "noisemap20-stage2/attribution"


def get(f):
    return json.loads(f.read_bytes())


def transfer(x, name=None):
    obj = get(x)
    dump(out / (name or x.name), obj)
    return obj


transfer(ROOT / "audit/retention.json")
for k in [
    "lock",
    "strata",
    "dose",
    "oof",
    "natural",
    "robust",
    "coverage",
    "interaction",
]:
    transfer(ROOT / (k + ".json"))
scores = transfer(ROOT / "single.json")
ref = {}
for n in ["256", "992"]:
    ref[n] = {}
    for k in ["G0", "G2"]:
        transfer(ROOT / f"score/{n}/60/refit-{k}.json", f"refit-{k}-{n}.json")
    ref[n]["fixed"] = get(prev / f"controls/{n}/60/G2-minus-G0.json")["direct"]
    ref[n]["refit"] = get(ROOT / f"score/{n}/60/deployment-delta.json")
dump(out / "refit.json", ref)
trace = {}
report = {}
for tag in ["repair", "refresh", "matched"]:
    path = ROOT / "branches/train" / tag
    meta = get(path / "config.json")
    a = get(path / "trace.json")
    prevmeta = get(src / "g19/train/G0/config.json")
    for k in [
        "source",
        "epochs",
        "seed",
        "shape",
        "order",
        "z",
        "frozen",
        "optimizer_tensors",
        "lr_schedule",
    ]:
        assert meta[k] == prevmeta[k]
    trace[tag] = a
    assert np.isfinite([[q["loss"], q["norm"]] for q in a]).all()
    report[tag] = dict(
        step=len(a),
        budget=6650,
        source=meta["source"],
        order=meta["order"],
        targets=meta["slots"],
        completed_epochs=len(a) // 665,
        overflows=sum(q["retries"] for q in a),
        status="in_progress",
    )
n = min(map(len, trace.values()))
trace["G0"] = get(src / "g19/final/G0/trace.json")
for j in range(n):
    for key in ["rows", "requests", "seeds", "noise", "times", "step", "epoch", "lr"]:
        assert all(a[j][key] == trace["repair"][j][key] for a in trace.values())
dump(
    out / "continuations.json",
    dict(
        asof=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        compared_steps=n,
        arms=report,
    ),
)
proof = dict()
for name in ["full", "neg", "high", "heads"]:
    d = get(ROOT / name / "fit.json")
    record = {
        k: d[k]
        for k in [
            "split",
            "logs",
            "generator",
            "training_hash",
            "validation_hash",
            "labels",
        ]
    }
    record["seeds"] = []
    for s in d["seeds"]:
        assert sha(ROOT / name / ("readout-%d.pt" % s["seed"])) == s["weights"]
        record["seeds"].append({k: s[k] for k in ["seed", "epoch", "weights", "mse"]})
    if name != "heads":
        assert sha(ROOT / name / "labels.npz") == d["labels"]
        record.update(calls=d["training_calls"], solo=d["other_calls"])
    proof[name] = record
for name in ["V1", "V2", "V3", "shift"]:
    proof[name] = [
        dict(
            seed=s,
            weights=sha(ROOT / f"switch/{name}-{s}-main.pt"),
            epoch=int(np.load(ROOT / f"switch/{name}-{s}-main.npz")["epoch"]),
        )
        for s in [19, 37, 71]
    ]
proof["locked"] = sha(ROOT / "lock.json")
proof["routes"] = sha(ROOT / "routes.npz")
proof["matched"] = get(Path(os.environ["QROOT"]) / "matched/200/verified.json")["full"]
proof["matched"] = {
    k: proof["matched"][k] for k in ("epoch", "step", "frozen", "archive", "tensors")
}
dump(out / "fitting.json", proof)


def csvwrite(f, header, rows):
    with (out / f).open("w", newline="") as w:
        writer = csv.writer(w, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


grid = []
for tag in ["D0", "neg", "High", "MF"]:
    rep = transfer(ROOT / f"{tag}-discovery.json")
    for base, panel in rep.get("panels", {"native": rep}).items():
        for k in ["8", "16", "32"]:
            for method, v in panel[k].items():
                if method == "deltas":
                    continue
                for metric, val in v.items():
                    if metric == "first_cdf":
                        continue
                    grid.append([tag, base, k, method, metric, *val])
csvwrite(
    "acquisition.csv",
    ["model", "start", "budget", "method", "metric", "mean", "low", "high"],
    grid,
)
grid = []
for name, table in scores["levels"].items():
    for metric, val in table.items():
        grid.append([name, "level", metric, *val])
for name, table in scores["comparisons"].items():
    for metric, val in table["delta"].items():
        grid.append([name, "delta", metric, *val])
csvwrite("single.csv", ["model", "stat", "metric", "mean", "low", "high"], grid)
print("complete", n, len(grid))
