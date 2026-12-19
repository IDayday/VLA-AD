"""Intervene on frozen v1 checkpoints. No retraining, target data, or reranking.

Use a merged private mf8-repeat-{19,37,71} directory as --run and supply
the original C2 environment. One device per process. Only writes aggregates.
The eight controlled requests share a raw tape. Scores here are NOT the
separate autonomous single-trajectory metric. Off-distribution wiring probes
are descriptive interventions, not additional trained methods.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
V1 = HERE.parent / "noisemap19-intent-learning"
RESULTS = HERE.parent / "noisemap19-intent-learning-results"
IDS = np.arange(8)
SWAP = np.array([1, 0, 3, 2, 6, 7, 4, 5])  # self-inverse, with no fixed points
ORIGINAL = {"c2": "null", "prior": "g", "intent": "e", "joint": "eg", "balanced": "eg"}


def interventions(arm):
    # The prior-only adapter was trained on a constant zero code. Enabling an
    # unseen random one-hot input to it would not measure learned conditioning.
    if arm in ("prior", "c2"):
        return ("null", "g")
    return ("null", "g", "e", "eg", "e_wrong_g", "centered_e")


def wiring(tag, prior, encode):
    e, m, s = encode(IDS, "joint", prior)
    if tag in ("null", "g"):
        e = np.zeros_like(e)
    if tag in ("null", "e", "centered_e"):
        m, s = np.zeros_like(m), np.ones_like(s)
    if tag == "e_wrong_g":
        m, s = m[SWAP], s[SWAP]
    return e, m, s


def metrics(t, support):
    """Trace shape [frames,keys,requests,5] with actual, plan, F, PDMS, NC."""
    actual, plan, f, pdms, nc = np.moveaxis(t, -1, 0)
    passed = f.astype(bool)
    n = support.sum(1)
    correct = (actual == IDS) & passed
    hit = correct & support[:, None, :]
    stable = hit.all(axis=1)
    h = hit.sum(2)
    m = stable.sum(1)

    def ratio(a, b):
        return np.divide(a, b, out=np.full(len(b), np.nan), where=b > 0)

    # Under a random permutation of request names, expected pooled matched
    # fraction is F/8 for the same realized array. This is an exact reference.
    def mean(x):
        return x.mean((1, 2))

    vals = dict(hit=ratio(h.mean(1), n),
                pair=ratio((h * (h - 1)).mean(1), n * (n - 1)),
                stable_hit=ratio(m, n), stable_pair=ratio(m * (m - 1), n * (n - 1)),
                F=mean(f), PDMS=mean(pdms), NC=mean(nc), all_hit=mean(correct),
                plan_hit=mean(plan == IDS), net=mean(correct) - mean(f) / 8,
                assigned_elsewhere=mean((actual == SWAP) & passed))
    for i in IDS:
        own = correct[:, :, i].mean(1)
        other = (((actual == i) & passed).sum(2).mean(1) - own) / 7
        vals[f"net_{i}"] = own - other
        vals[f"hit_{i}"] = np.where(support[:, i], own, np.nan)
        vals[f"stable_{i}"] = np.where(support[:, i], stable[:, i], np.nan)
    return vals, m


def log_mean(v, logs, bootstrap=False):
    ok = np.isfinite(v)
    if not np.any(ok):
        return dict(frames=0, logs=0, mean=None)
    g = np.unique(logs[ok], return_inverse=True)[1].ravel()
    q = np.bincount(g, weights=v[ok]) / np.bincount(g)
    z = dict(frames=int(ok.sum()), logs=len(q), mean=float(q.mean()))
    if bootstrap and len(q) >= 2:
        rng = np.random.default_rng(191937)
        samples = q[rng.integers(0, len(q), (4000, len(q)))].mean(1)
        z["interval"] = np.quantile(samples, [.025, .975]).tolist()
    return z


def summarize(traces, support, logs):
    vals, out, contrasts = {}, {}, {}
    for label, t in traces.items():
        v, m = metrics(t, support)
        vals[label] = v
        out[label] = dict(metrics={k: log_mean(x, logs) for k, x in v.items()},
                          two_both_frames=int((m >= 2).sum()),
                          multi_frames=int((support.sum(1) >= 2).sum()))
        # Inverse permutation gives the response viewed from the Gaussian
        # label instead of the explicit label, without spending extra draws.
        if label.endswith("/e_wrong_g"):
            alt = label.replace("e_wrong_g", "wrong_e_g")
            a, count = metrics(t[:, :, SWAP], support)
            vals[alt] = a
            out[alt] = dict(metrics={k: log_mean(x, logs) for k, x in a.items()},
                            two_both_frames=int((count >= 2).sum()),
                            multi_frames=int((support.sum(1) >= 2).sum()))

    def diff(name, terms):
        if all(t in vals for t in terms):
            contrasts[name] = {
                k: log_mean(sum(coef * vals[tag][k] for tag, coef in terms.items()),
                            logs, bootstrap=True)
                for k in ("hit", "pair", "stable_pair", "net", "F", "PDMS", "NC")}

    for arm in sorted({k.split("/")[0] for k in vals}):
        for a, b in [("e", "null"), ("g", "null"), ("eg", "e"), ("eg", "g"),
                     ("eg", "e_wrong_g"), ("eg", "wrong_e_g"), ("centered_e", "e")]:
            diff(f"{arm}/{a}-{b}", {arm+"/"+a: 1, arm+"/"+b: -1})
        diff(arm+"/interaction", {arm+"/eg": 1, arm+"/e": -1, arm+"/g": -1, arm+"/null": 1})
    diff("prior_g-c2_g", {"prior/g": 1, "c2/g": -1})
    diff("prior_source_lift_minus_c2", {"prior/g": 1, "prior/null": -1, "c2/g": -1, "c2/null": 1})
    return dict(arms=out, paired_log_contrasts=contrasts)


def self_test():
    support = np.ones((3, 8), bool)
    support[2] = False
    t = np.ones((3, 2, 8, 5))
    t[..., 0] = IDS
    v, m = metrics(t, support)
    np.testing.assert_allclose(v["net"], .875)
    assert m.tolist() == [8, 8, 0] and np.isnan(v["pair"][2])
    t[:, 1, :, 0] = 3
    v, m = metrics(t, support)
    assert m.tolist() == [1, 1, 0] and v["stable_pair"][0] == 0
    t[..., 0] = SWAP
    r = summarize({"joint/e_wrong_g": t}, support, np.array([1, 2, 3]))
    assert r["arms"]["joint/wrong_e_g"]["two_both_frames"] == 2
    t[..., 0] = 2
    np.testing.assert_allclose(metrics(t, support)[0]["net"], 0)
    json.dumps(r, allow_nan=False)
    print("probe_v1 CPU checks passed")


def run(args):
    src = args.run.resolve()
    cfg = json.loads((src / "options.json").read_text())
    if cfg["mode"] not in ("pilot", "repeat") or cfg["epochs"] != 8 or cfg["batch"] != 4:
        raise ValueError("Need an original 8-epoch, batch-4 v1 pilot or repeat")
    keys = [int(cfg["eval_key"]), args.second_key]
    if keys[0] == keys[1] or min(keys) < 0:
        raise ValueError("Choose two different non-negative tape keys")
    sha = json.loads((RESULTS / src.name / "weights.json").read_text())

    def checked(name):
        p = src / name
        if hashlib.sha256(p.read_bytes()).hexdigest() != sha[name]:
            raise ValueError("Checkpoint hash mismatch for " + name)
        return p

    sys.path.insert(0, str(V1))
    import cache8
    import bridge
    import dit
    import maneuvers as mf
    import torch

    arms = args.arms.split(",")
    if set(arms) - ORIGINAL.keys() or len(set(arms)) != len(arms):
        raise ValueError("Expected distinct entries in " + ",".join(ORIGINAL))
    prior = dict(np.load(checked("prior.npz"), allow_pickle=False))
    model, ctx = bridge.create()
    data = cache8.load("eval" if cfg["mode"] == "repeat" else "cal")
    if args.limit:
        data = data[:args.limit]
    mf.prepare(data)
    logs = np.array([r["log"] for r in data])
    natural = np.array([r["natural"] for r in data])
    support = np.stack([r["support"] for r in data])
    traces, replay_gap = {}, {}
    for arm in arms:
        adapter = None
        if arm != "c2":
            adapter = dit.Adapter(model)
            adapter.load_state_dict(torch.load(checked(f"{arm}/adapter-8.pt"),
                                               map_location=model.ddim_t.device, weights_only=True))
            adapter.eval()
        tags = interventions(arm)
        codes = [wiring(t, prior, mf.encoding) for t in tags]
        stack = []
        for i, r in enumerate(data):
            row = r["row"]
            obs = ctx([row] * 4)
            plans = []
            for tag, code in zip(tags, codes, strict=True):
                net = adapter
                if tag == "centered_e":
                    def centered(z):
                        return adapter(z) - adapter(torch.zeros_like(z))
                    net = centered
                for k in keys:
                    tape = [k * 1000000 + 32 * i + 1] * 4
                    for j in (0, 4):
                        x = dit.sample(model, net, obs, tuple(a[j:j+4] for a in code), tape)
                        plans.append(x.cpu().numpy())
            p = np.concatenate(plans)
            v = cache8.replay8([row] * len(p), p)
            stack.append(np.column_stack((mf.classify(v["track"]), mf.classify(p),
                                          v["F"], v["PDMS"], v["NC"])).reshape(len(tags), 2, 8, 5))
        arr = np.stack(stack)
        for j, tag in enumerate(tags):
            traces[arm + "/" + tag] = arr[:, j]
        ref = np.load(src / arm / "trace.npy", allow_pickle=False)[:len(data), 1:9, 1:]
        current = traces[arm + "/" + ORIGINAL[arm]][:, 0]
        np.testing.assert_allclose(current, ref, atol=1e-5, rtol=1e-6)
        replay_gap[arm] = float(np.max(np.abs(current - ref)))
        print(arm, "verified", len(data), "frames", flush=True)
    result = dict(seed=cfg["seed"], keys=keys, limit=args.limit, names=mf.NAMES,
                  mismatch=SWAP.tolist(), replay_max_abs=replay_gap,
                  requests=len(traces) * len(data) * 16,
                  interpretation="Controlled requests only. wrong_e_g reindexes e_wrong_g.")
    for name, take in (("natural", natural), ("turn_only", ~natural)):
        if take.any():
            result[name] = summarize({k: v[take] for k, v in traces.items()}, support[take], logs[take])
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run", type=Path, help="Original merged mf8-repeat-19 (or 37, 71) directory")
    ap.add_argument("--out", type=Path, help="Fresh aggregate JSON file, outside the original run")
    ap.add_argument("--limit", type=int, default=0, help="First N rows, for smoke only")
    ap.add_argument("--second-key", type=int, default=137)
    ap.add_argument("--arms", default="c2,intent,prior,joint")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    elif not args.run or not args.out or args.limit < 0 or args.out.exists():
        ap.error("Need --run, unused --out and nonnegative --limit")
    else:
        os.umask(0o077)
        os.environ["SLOT"] = "B"
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["RUN_ROOT"] = tmp
            run(args)
