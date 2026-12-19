"""Read the private P2 output and emit aggregate deployment checks only."""
from pathlib import Path
import os, sys, json, numpy as np, hashlib

sys.path.insert(0, os.environ["V"])
import p2_schedule as ps
import p2_bank as bank

root = Path(os.environ["WORK"])
src = Path(os.environ["V"])
info = {}
seen = set()
for fold in ["train", "cal", "eval"]:
    rows = bank.scenes(fold, None)
    logs = {r["log"].rsplit("_", 2)[0] for r in rows}
    assert not seen & logs
    seen |= logs
    seeds = [91] if fold == "train" else [239, 91, 137]
    keys = {}
    banks = []
    for seed in seeds:
        b = ps.read(root / f"{fold}-{seed}.npz")
        banks.append(b)
        assert b["token"].tolist() == [r["token"] for r in rows]
        ms = [
            json.loads(
                (
                    root / f"{fold}-parts" / str(j) / f"mf-{seed}" / "manifest.json"
                ).read_text()
            )
            for j in range(16)
        ]
        assert all(
            m["checkpoint_sha256"] == bank.SHA
            and m["revision"] == bank.REV
            and m["seed"] == seed
            for m in ms
        )
        assert sum(m["scenes"] for m in ms) == len(rows)
        keys[seed] = dict(
            slots=b["PDMS"].size,
            zero=int((b["PDMS"] == 0).sum()),
            max_parity=max(m["official_base_max_abs"] for m in ms),
            max_solo=max(m["single_vs_pool_max_abs"] for m in ms),
        )
    d = dict(n=len(rows), logs=len(logs), seeds=keys)
    if fold != "train":
        a, b, c = banks
        pools = [ps.rollout(a, "uniform", a["pi"])]
        base = ps.per_class(pools[0], pools[0]["F"])
        # Optimistic upper bound ignores any improvement within known classes.
        ceilings = []
        allstrict = []
        rescue = []
        for data in (b, c):
            x = {k: data[k].reshape(len(rows), 128) for k in ps.FIELDS}
            x["req"] = np.repeat(np.arange(8), 16)[None, :].repeat(len(rows), 0)
            best = ps.per_class(x, x["F"])
            prev = base.max(1)
            ceilings.append(
                (base < 0)
                & (prev[:, None] >= 0)
                & (best >= np.maximum(0.90, prev + 0.02)[:, None] - ps.TOL)
            )
            res, classes = ps.measure(base, x)
            allstrict.append(classes["strict"])
            rescue.append(res["rescue"])
        d["upper_same_new_class"] = int(np.logical_and(*ceilings).any(1).sum())
        d["full_pool_same_strict"] = int(np.logical_and(*allstrict).any(1).sum())
        d["full_pool_rescue"] = [int(v.sum()) for v in rescue]
        d["upper_by_key"] = [int(w.any(1).sum()) for w in ceilings]
        arms = {}
        x = json.loads((root / f"{fold}-router.json").read_text())
        for arm in x["runs"]["19"]:
            runs = [r[arm] for r in x["runs"].values()]
            arms[arm] = dict(
                variance=float(np.mean([r["fixed_variance"] for r in runs])),
                auc=np.mean([r["normalized_auc"] for r in runs], 0).tolist(),
                start=runs[0]["curve"][0],
                end={
                    k: np.mean([r["curve"][-1][k] for r in runs], 0).tolist()
                    for k in runs[0]["curve"][0]
                },
            )
        d["router"] = arms
    info[fold] = d
print(
    json.dumps(
        dict(
            upstream=bank.REV,
            weight=bank.SHA,
            code={
                file.name: hashlib.sha256(file.read_bytes()).hexdigest()
                for file in [
                    src / n
                    for n in (
                        "mf_export.py",
                        "p2_bank.py",
                        "p2_schedule.py",
                        "router_lab.py",
                        "retry_oof.py",
                        "retry_decision.py",
                    )
                ]
            },
            folds=info,
        ),
        indent=2,
        allow_nan=False,
    )
)
