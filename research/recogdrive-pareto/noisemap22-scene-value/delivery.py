"""Frozen D0 live check. Only the chosen raw proposal goes to a separate simulator process."""
import argparse
import hashlib
import json
import os
import time
from itertools import combinations
from pathlib import Path

import numpy as np

from scene import Predictor, op
import segments
import live

PROOFS = Path(__file__).resolve().parent.parent / "noisemap21-direct-results"


def kind(k):
    live.check(k in (1, 16), "only K=1 or K=16")
    return "one" if k == 1 else "pool"


class Decision:
    """Adapter to the original select_plan. Intent receives no proposed trajectory."""
    def __init__(self, model, context):
        self.model = model
        self.context = context

    def pick(self, x, size, *args):
        v = np.asarray(self.model.scores(x, self.context, *args))
        live.check(v.shape == (1, size) and np.isfinite(v).all(), "prediction")
        return v.argmax(1)

    def intent(self, x):
        return self.pick(x, 8)

    def choose(self, x, plans, requests):
        return self.pick(x, 16, plans, requests)


def generate(a):
    import torch
    import curve
    import extract
    import table
    from export_bridge import cohort

    live.check(0 <= a.rank < a.world <= 256, "sharding")
    dst = a.out / f"part-{a.rank}.npz"
    live.check(not dst.exists() and not (a.out / "scores.npz").exists(), "output exists")
    a.out.mkdir(parents=True, exist_ok=True)
    model = Predictor(a.models, a.arm, kind(a.k))
    rows = cohort()[128:][a.rank::a.world]
    tokens = np.load(Path(os.environ["NAV8"]) / "tokens.npy", allow_pickle=False)
    live.check((Path(os.environ["FEATURE_LOCAL"]) / "complete").read_text().strip()
               == hashlib.sha256(tokens.tobytes()).hexdigest(), "VLM feature cache")
    extract.device()
    agent, sha = table.load("D0")
    live.check(sha == live.ARCHIVE, "D0-200 archive")
    records = []
    with torch.inference_mode():
        for i in rows:
            token = str(tokens[i])
            x = curve.read(i, token)
            for key in live.KEYS:
                noise = curve.rng(token, key, "control").standard_normal((a.k, 6, 1, 8, 3))
                eps = torch.as_tensor(noise, dtype=torch.float32, device="cuda")
                torch.cuda.synchronize()
                start = time.monotonic()
                # Include sequence pooling and device transfer for all new arms.
                context = segments.blocks(x["last_hidden_state"][0].float().cpu().numpy())[None]
                result = live.plan_once(agent, Decision(model, context), x, eps)
                torch.cuda.synchronize()
                records.append((*result, time.monotonic() - start))
    p, z, native, chosen, elapsed = [np.asarray(v) for v in zip(*records)]
    with dst.open("xb") as f:
        np.savez(f, row=rows, keys=live.KEYS, rank=a.rank, world=a.world, arm=a.arm,
                 k=a.k, sha=sha, digest=model.signature, plans=p.reshape(-1, 2, 8, 3),
                 z=z.reshape(-1, 2), native=native.reshape(-1, 2),
                 chosen=chosen.reshape(-1, 2), elapsed=elapsed.reshape(-1, 2))


def stats(y, z):
    from assess import cache
    d = cache.metrics(y, z)
    s, nc, dac, p, ttc, comfort = np.moveaxis(y[..., :6], -1, 0)
    gate = nc * dac
    costs = dict(gate_loss=1-gate, progress_loss=gate*5*(1-p)/12,
                 ttc_loss=gate*5*(1-ttc)/12, comfort_loss=gate*2*(1-comfort)/12)
    np.testing.assert_allclose(s+sum(costs.values()), 1, atol=1e-6, rtol=0)
    d.update(costs, pass_loss=d["F"]*(1-s), fail_loss=(1-d["F"])*(1-s),
             zero=(s == 0).astype(float), S90=(s >= .9).astype(float))
    return d


def same_slots(a, b):
    # The legacy audit counted the number of axes of np.where instead of matches.
    live.check(a["k"] == b["k"], "incompatible budgets")
    mask = (a["z"] == b["z"]) & (a["chosen"] == b["chosen"])
    for field in ("plans", "y"):
        np.testing.assert_array_equal(a[field][mask], b[field][mask])
    return dict(matched_pairs=int(mask.sum()), pairs=int(mask.size),
                matched_classes=int((a["z"] == b["z"]).sum()))


def load_run(folder, rows, native, models=None, proof=None):
    path = folder / "scores.npz"
    meta, raw = live.join(folder, rows)
    name = f"{meta['arm']}-{meta['k']}"
    if proof is not None:
        rec = proof[name]
        live.check(hashlib.sha256(path.read_bytes()).hexdigest() == rec["score_sha256"]
                   and hashlib.sha256(raw["plans"].tobytes()).hexdigest() == rec["plan_sha256"]
                   and meta["digest"] == rec["digest"], "old archive hash")
    else:
        model = Predictor(models, meta["arm"], kind(meta["k"]))
        live.check(model.signature == meta["digest"], "new weight hash")
    with np.load(path, allow_pickle=False) as a:
        for k, v in dict(**meta, keys=live.KEYS, row=rows).items():
            np.testing.assert_array_equal(a[k], v)
        for k in ("elapsed", "z", "native", "chosen"):
            np.testing.assert_array_equal(a[k], raw[k])
        np.testing.assert_array_equal(a["native"], native)
        y = a["y"]
    live.check(y.shape == (256, 2, 9), "score shape")
    op.base.validate(y)
    return name, dict(**meta, **raw, y=y)


def baseline(a):
    from assess import cache
    proof = json.loads((PROOFS / "integrity.json").read_bytes())
    expected = json.loads((PROOFS / "paired.json").read_bytes())["levels"]
    values = {}
    rows = None
    for tag in ("D0", "A", "IL"):
        with np.load(a.z / "view/direct" / tag / "scores.npz", allow_pickle=False) as b:
            if tag == "D0":
                live.check(b["sha"].item() == live.ARCHIVE, "D0 archive")
                rows = b["row"]
                live.check(len(rows) == 256 and len(set(rows)) == 256, "panel size")
            ii = op.base.at(b["row"], rows)
            np.testing.assert_array_equal(b["keys"], live.KEYS)
            for arm in (("D0", "V3", "FullR") if tag == "D0" else (tag,)):
                j = b["names"].tolist().index(arm)
                z = b["z"][ii, j, None]
                if arm == "D0":
                    native = np.repeat(z, 2, 1)
                d = stats(b["y"][ii, j], z)
                if tag != "D0":
                    for key in ("W", "WS", "W90"):
                        del d[key]
                values[arm] = d
    groups, split = op.base.design(a.p1)
    live.check(len(set(groups[rows])) == 13 and (split[rows] == 1).all()
               and not set(groups[rows]) & set(groups[split == 0]), "logs")
    ci = cache.ci_fn(groups[rows])
    return proof, expected, values, rows, native, ci


def verified_levels(values, ci, expected):
    levels = {key: ci(d) for key, d in values.items()}
    for key, estimates in levels.items():
        for t, archived in expected[key].items():
            np.testing.assert_allclose(estimates[t], archived, atol=1e-6, rtol=0)
    return levels


def previous(a):
    """Re-read only prior delivered outputs. No unobserved slot labels are inferred."""
    from assess import cache
    proof, expected, values, rows, native, ci = baseline(a)
    report = dict(frames=256, logs=13, keys=live.KEYS, budgets={},
                  scope="Hindsight among three deliveries only. Diagnostic, not deployable.")
    for k, reference in ((1, "mse-1"), (16, "direct-16")):
        names = [f"{arm}-{k}" for arm in op.ARMS]
        runs = {}
        for key in names:
            old, rec = load_run(a.z / "main/live" / key, rows, native, proof=proof)
            live.check(old == key, "old arm mismatch")
            runs[key] = rec
            values[key] = stats(rec["y"], rec["z"])
        matches = {x + "__" + y: same_slots(runs[x], runs[y]) for x, y in combinations(names, 2)}
        # Max over the three *delivered* scores. Also evaluate the arm winning on
        # one key on the other key, keeping the same scene. Ties use op.ARMS order.
        scores = np.stack([values[key]["S"] for key in names], axis=-1)
        best = scores.max(-1)
        opposite = np.take_along_axis(scores, scores[:, ::-1].argmax(-1, keepdims=True), -1)[..., 0]
        fixed = values[reference]["S"]
        diag = ci(dict(union_max_S=best, union_gain=best-fixed, other_key_S=opposite,
                       other_key_gain=opposite-fixed,
                       common_arm_max_mean_S=scores.mean(1).max(-1),
                       any_S90=(best >= .9).astype(float),
                       any_W90=np.maximum.reduce([values[key]["W90"] for key in names])))
        report["budgets"][str(k)] = dict(reference=reference, shared=matches, diagnostic=diag)
    report["levels"] = verified_levels(values, ci, expected)
    report["paired"] = {x + "_minus_" + y: cache.deltas(ci, values[x], values[y])
                        for x, y in (("direct-16", "mse-1"), ("direct-16", "rank-16"),
                                     ("direct-16", "mse-16"), ("mse-1", "D0"),
                                     ("mse-1", "direct-1"), ("mse-1", "rank-1"))}
    with a.output.open("x") as f:
        json.dump(report, f, indent=1, allow_nan=False)
        f.write("\n")
    print({k: v["diagnostic"]["union_max_S"] for k, v in report["budgets"].items()})


def compare(a):
    from assess import cache
    proof, expected, values, rows, native, ci = baseline(a)
    models = a.models or a.out.parent.parent / "models"
    name, cur = load_run(a.out, rows, native, models)
    k = cur["k"]
    same = {name: cur}
    prev_names = [f"{arm}-{k}" for arm in op.ARMS] + (["mse-1"] if k == 16 else [])
    for key in prev_names:
        old, rec = load_run(a.z / "main/live" / key, rows, native, proof=proof)
        live.check(old == key, "old arm mismatch")
        values[old] = stats(rec["y"], rec["z"])
        if rec["k"] == k:
            same[key] = rec
    levels = verified_levels(values, ci, expected)
    for folder in a.other:
        alt, rec = load_run(folder, rows, native, models)
        live.check(rec["k"] == k and alt not in same, "alternative name or budget")
        same[alt] = rec
    matches = {x + "__" + y: same_slots(same[x], same[y]) for x, y in combinations(same, 2)}
    for key, rec in same.items():
        live.check(key not in values or key in prev_names, "duplicate model")
        values[key] = stats(rec["y"], rec["z"])
        levels[key] = ci(values[key])
    deltas = {key: cache.deltas(ci, values[name], d) for key, d in values.items() if key != name}
    guards = {ref: all(deltas[ref][metric][1] >= limit
                       for metric, limit in (("F", -1), ("W", -1), ("WS", -.5)))
              for ref in ("D0", "V3", "FullR", f"mse-{k}", f"direct-{k}")}
    report = dict(arm=name, digest=cur["digest"], k=k, generated=k*512, scored=512,
                  frames=256, logs=13, keys=live.KEYS, levels=levels, new_minus=deltas,
                  protected=guards, shared=matches,
                  latency_seconds_p50_p95=np.quantile(cur["elapsed"], [.5, .95]).tolist())
    if cur["arm"] in ("token_direct","token_part"):
        obj = cur["arm"].split("_")[1]
        others = (f"global_{obj}-{k}",f"token_mse-{k}",f"global_mse-{k}")
        if all(m in values for m in others):
            g,t,h = (values[m] for m in others)
            report["interaction"] = ci({m:values[name][m]-g[m]-t[m]+h[m]
                                         for m in ("S","F","W90","TTC","P")})
    with a.output.open("x") as f:
        json.dump(report, f, indent=1, allow_nan=False)
        f.write("\n")
    print(name, levels[name]["S"], guards)


if __name__ == "__main__":
    live.check(__debug__, "run without -O")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("models", type=Path)
    g.add_argument("arm")
    g.add_argument("k", type=int, choices=(1, 16))
    g.add_argument("out", type=Path)
    g.add_argument("--rank", type=int, default=0)
    g.add_argument("--world", type=int, default=1)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("--workers", type=int, default=14)
    p = sub.add_parser("previous")
    for arg in ("z", "p1", "output"):
        p.add_argument(arg, type=Path)
    c = sub.add_parser("compare")
    for arg in ("z", "p1", "out", "output"):
        c.add_argument(arg, type=Path)
    c.add_argument("--models", type=Path)
    c.add_argument("--other", type=Path, action="append", default=[])
    args = ap.parse_args()
    {"generate": generate, "score": live.score, "compare": compare, "previous": previous}[args.cmd](args)
