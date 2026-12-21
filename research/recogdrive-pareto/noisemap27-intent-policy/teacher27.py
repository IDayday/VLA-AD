"""Feedback diagnostics on D0's reused 48-key panel. Never exports rows or training labels."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "noisemap21-direct-value"))
from assess import cache

COUNTS = (1, 2, 3, 4, 8, 16, 32)
RULES = ("mean", "winner", "repeat", "ws")
PRIMARY = ("S", "F", "W", "WS", "W90", "S90", "zero", "low60", "severe")


def choices(prefix):
    """No holdout argument. Each key supplies all eight requests. Break ties by class index."""
    s = prefix[..., 0]
    mean = s.mean(1)
    w = cache.metrics(prefix, np.arange(8))
    ok = w["W90"].sum(1) >= max(2, s.shape[1]//2 + 1)
    allowed = ok | ~ok.any(1, keepdims=True)
    scores = dict(mean=mean, winner=s.max(1), repeat=np.where(allowed, mean, -1.),
                  ws=w["WS"].mean(1))
    i = np.arange(len(mean))
    out = {}
    for name, objective in scores.items():
        z = objective.argmax(1)
        details = dict(tied_top=((objective == objective.max(1, keepdims=True)).sum(1) > 1),
                       repeat_supported=ok[i, z])
        if name == "winner":
            details["peak_minus_selected_mean"] = objective[i, z] - mean[i, z]
        out[name] = z, mean[i, z], details
    return out


def groups():
    # Each key appears exactly three times, once per position. Windows are NOT independent.
    order = np.random.default_rng(2703).permutation(32)
    return order[(np.arange(32)[:, None] + np.arange(3)) % 32]


def request_controls(fixed, raw, ci, project, discovery_s, constant):
    """Compare identical request marginals with and without scene pairing. No fitted models."""
    arms = ("D0", "Dense4096", "mean32")
    always = [f"always_{j}" for j in range(8)]
    nlog = len(project)
    # Same paired log draws as cache.ci_fn. Recompute marginal frequencies inside each draw.
    draws = np.random.default_rng(1957).multinomial(nlog, np.ones(nlog)/nlog, 10000)/nlog
    w = np.vstack([np.ones(nlog)/nlog, draws])
    by_log = project @ np.column_stack([raw[k]["S"] for k in always])
    global_scores = w @ by_log

    def triple(a):
        return (100*np.r_[a[0], np.quantile(a[1:], [.025, .975])]).tolist()

    def switches(a, b):
        diff = {k: raw[a][k]-raw[b][k] for k in PRIMARY}
        diff.update(changed=(fixed[a][0] != fixed[b][0]).astype(float),
                    gained=np.maximum(0., diff["S"]), given_back=np.maximum(0., -diff["S"]))
        return ci(diff)

    pct, mix, parts = {}, {}, {}
    for arm in arms:
        prob = project @ np.eye(8)[fixed[arm][0]]
        pct[arm] = (100*prob.mean(0)).tolist()
        # Expected S under independent request assignment, not a simulated single permutation.
        global_mix = ((w @ prob)*global_scores).sum(1)
        log_mix = w @ (prob*by_log).sum(1)
        routed = w @ (project @ raw[arm]["S"])
        mix[arm] = dict(global_independent=triple(global_mix), log_independent=triple(log_mix),
                        routed=triple(routed))
        parts[arm] = dict(frequency=global_mix, between_logs=log_mix-global_mix,
                          within_log=routed-log_mix, total=routed)
    delta = {k: parts["mean32"][k]-parts["Dense4096"][k] for k in parts["mean32"]}
    np.testing.assert_allclose(delta["frequency"]+delta["between_logs"]+delta["within_log"],
                               delta["total"], atol=1e-12, rtol=0)
    return dict(
        notes="Request order 0..7. Constant maximizes equal-log discovery S over the first 32 keys. "
              "Its contrasts condition on that fixed choice. No held-key optimization. "
              "Independent draws preserve marginal request probabilities globally or within log. "
              "Mean32 minus Dense4096 S splits into global frequency, between-log association "
              "and within-log frame association. Recompute proportions in each paired bootstrap. "
              "Descriptive decomposition only. Switch gains and losses are unconditional contributions.",
        constant_request=constant, discovery_S_by_request=(100*discovery_s).tolist(),
        request_pct=pct, always={a: ci({k: raw[a][k] for k in PRIMARY}) for a in always},
        mean32_minus_constant=switches("mean32", always[constant]),
        Dense_minus_constant=switches("Dense4096", always[constant]),
        mean32_minus_Dense=switches("mean32", "Dense4096"),
        matched_frequencies_S=mix, mean32_minus_Dense_parts={k: triple(v) for k, v in delta.items()})


def evaluate(y, logs, native, v):
    n = len(y)
    cache.require(n > 0 and y.shape == (n, 48, 8, 9) and logs.shape == native.shape == (n,)
                  and native.dtype.kind in "iu" and np.isin(native, np.arange(8)).all()
                  and v.shape == (n, 8) and np.isfinite(v).all(), "panel or routes")
    cache.validate(y)
    i = np.arange(n)
    discovery = y[:, :32]
    dense = v.argmax(1)
    fixed = {"D0": (native, None, {}), "Dense4096": (dense, v[i, dense], {})}
    for k in COUNTS:
        fixed.update({f"{name}{k}": item for name, item in choices(discovery[:, :k]).items()})
    windows = [choices(discovery[:, keys]) for keys in groups()]
    _, ii, count = np.unique(logs, return_inverse=True, return_counts=True)
    project = (np.eye(len(count))[ii] / count).T
    weights = 1. / (count[ii] * len(count))
    discovery_s = weights @ discovery[..., 0].mean(1, dtype=float)
    constant = int(discovery_s.argmax())
    always = {f"always_{j}": (np.full(n, j), None, {}) for j in range(8)}

    # All requests are locked before reading the last 16 outcomes. Neither held best nor
    # the 32-key reference is allowed to filter frames or select a different request.
    hold = y[:, 32:]
    s = hold[..., 0]
    ref = fixed["mean32"][0]
    value = s.mean(1, dtype=float)
    old = s[i, :, dense]
    supply = s.max(2) >= .9

    def measure(z, estimate, aux):
        yy = hold[i, :, z]
        selected = yy[..., 0]
        low = selected < .60
        r = cache.metrics(yy, z[:, None])
        r.update(zero=selected == 0, S90=selected >= .90, low60=low, severe=low & supply,
                 new_collapse=low & supply & (old >= .60),
                 rescue_to90=(old < .60) & (selected >= .90))
        d = {k: a.mean(1, dtype=float) for k, a in r.items()}
        gap = value.max(1) - d["S"]
        d.update(reference32_minus_chosen=value[i, ref]-d["S"], agreement_ref32=z == ref,
                 optimistic_held16_gap=gap, within2_held16=gap <= .02 + 1e-7,
                 miss10_held16=gap > .10 + 1e-7, **aux)
        if estimate is not None:
            d["selected_bias"] = estimate - d["S"]
        if "peak_minus_selected_mean" in aux:
            d["peak_minus_held"] = aux["peak_minus_selected_mean"] + d["selected_bias"]
        return {k: np.asarray(a, dtype=float) for k, a in d.items()}

    raw = {name: measure(*item) for name, item in fixed.items()}
    ci = cache.ci_fn(logs)
    unconditional = {k: measure(*item) for k, item in always.items()}
    controls = request_controls({**fixed, **always}, {**raw, **unconditional},
                                ci, project, discovery_s, constant)
    sensitivity = {}
    for rule in RULES:
        rows = [measure(*w[rule]) for w in windows]
        arm = rule + "_cyclic3"
        raw[arm] = {k: np.mean([r[k] for r in rows], axis=0) for k in rows[0]}
        zz = np.stack([w[rule][0] for w in windows])
        raw[arm]["modal_share"] = np.max([(zz == j).mean(0) for j in range(8)], axis=0)
        sensitivity[rule] = [float(100 * (weights @ r["S"])) for r in rows]

    def paired(name, baseline):
        return ci({k: raw[name][k] - raw[baseline][k] for k in PRIMARY})

    return dict(
        scope="Reused development panel. No training. Only D0 and Dense4096 use observations alone. "
              "Teachers spend 8*k measured PDMS labels per scene to choose one request, "
              "then average single draws on disjoint keys. Not live K=1 or best-of-16 scores.",
        frames=n, logs=len(count), feedback_keys=[715200, 715231], evaluation_keys=[715232, 715247],
        rules="mean maximizes mean S, winner takes the request of a single peak, ws maximizes mean WS. "
              "repeat maximizes mean S among requests with >=2 and a strict majority of W90, "
              "falling back to mean. Lowest request index breaks ties.",
        notes="Triples are 100 x [mean, 95% lower, upper], equal logs, 10000 paired log bootstraps. "
              "selected_bias = selected discovery mean S (Dense4096 predicted V) minus held S. "
              "winner peak_minus_held also includes within-request peak selection. "
              "optimistic_held16_gap uses the best of 8 held means for diagnosis only. "
              "within2 and miss10 compare to that optimistic estimate in PDMS points. "
              "severe = S<60 with any S>=90 at the same redraw key. Collapses/rescues vs Dense4096. "
              "cyclic3 averages overlapping windows per frame before resampling logs.",
        levels={name: ci(d) for name, d in raw.items()},
        vs_Dense4096={a: paired(a, "Dense4096") for a in raw if a != "Dense4096"},
        vs_D0={a: paired(a, "D0") for a in raw if a != "D0"},
        vs_mean={rule+k: paired(rule+k, "mean"+k) for rule in RULES[1:]
                 for k in [*map(str, COUNTS), "_cyclic3"]},
        cyclic3=dict(key_offsets=groups().tolist(), S_by_window=sensitivity),
        request_controls=controls)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    import torch
    from eval23 import Decision, Frames, save
    root, p1, old = [Path(os.environ[k]) for k in ("NEW", "P1", "OLD")]
    x, _, _, routes, y, logs, sha = cache.load_panel(root, p1, None)
    with np.load(root/"pool/D0/scored.npz", allow_pickle=False) as f:
        ids = f["row"][128:]
    features = Frames(os.environ["FEATURE_LOCAL"], os.environ["NAV8"])
    features.verify(ids, x)
    ref = json.loads((ROOT/"noisemap23-scorer-results/Dense4096/cache.json").read_bytes())
    head = Decision(old/"Dense4096", 1, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    cache.require(head.signature == ref["locked_weights"]["Dense4096"][0], "Dense4096 V weights")
    pred = []
    for start in range(0, len(ids), 8):
        t, st = [torch.stack(u) for u in zip(*(features(j) for j in ids[start:start+8]))]
        pred.append(head.bind(t, st).v.cpu().numpy())
    report = evaluate(y, logs, routes["D0"], np.concatenate(pred))
    d0 = json.loads((ROOT/"noisemap21-direct-results/cache.json").read_bytes())["one"]["levels"]["D0"]
    dense = ref["one"]["levels"]["Dense4096"]
    levels = report["levels"]
    for name, archive in (("D0", d0), ("Dense4096", dense)):
        for key in archive.keys() & levels[name].keys():
            np.testing.assert_allclose(levels[name][key], archive[key], rtol=0, atol=2e-5,
                                       err_msg=name+" "+key)
    np.testing.assert_allclose(report["vs_Dense4096"]["mean32"]["S"],
                               dense["reference32_minus_chosen"], rtol=0, atol=2e-5)
    np.testing.assert_allclose(levels["mean32"]["S"][0], 93.617883, rtol=0, atol=2e-5)
    report.update(generator_sha=sha, Dense4096_V_sha=head.signature)
    save(a.output, report)
    print({k: levels[k]["S"] for k in ("D0", "Dense4096", "mean_cyclic3", "mean32")})


if __name__ == "__main__":
    main()
