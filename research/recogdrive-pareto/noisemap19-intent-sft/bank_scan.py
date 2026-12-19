"""CPU-only step audit. No feature tensors, C2 checkpoint or generated scores.

Use --demo for the analytic straight-road toy. Use --catalog with LABEL_ROOT and
BANK_ROOT to scan training scenes on the server. Optional --alpha-bar FILE accepts
a private copy of the active planner.ddpm_alphas_cumprod saved with numpy.save.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np

from condition_gap import condition_gap

HERE = Path(__file__).resolve().parent
INFERENCE = (80, 60, 40, 20, 0)


def norm_odo(y):
    # Mirrors ReCogDriveDiffusionPlanner.norm_odo at b199b2a. No clipping.
    return 2 * (np.asarray(y, float) + [1.57, 19.68, 1.67]) / [66.74, 42., 3.53] - 1


def alpha_schedule():
    # Same cosine schedule, 100 indices, float32 betas then cumulative product.
    x = np.linspace(0., 101., 101)
    power = np.cos(((x/101.)+.008)/1.008*np.pi*.5)**2
    power /= power[0]
    beta = np.clip(1.-power[1:]/power[:-1], 0., .999).astype(np.float32)
    return np.cumprod(1.-beta, dtype=np.float64).astype(np.float32).astype(float)


def straight_pair(separation):
    # v(0)=8 m/s. With a = +/- separation / 16 m/s^2, gap at 4 s is separation.
    t = np.arange(1, 9) * .5
    plans = np.zeros((2, 8, 3))
    plans[:, :, 0] = 8*t + np.array([[1.], [-1.]])*separation*t**2/32.
    return plans


def analytic_gap(pair, ab):
    # Binary equiprobable Y = y_bar +/- mu with no within-class variance.
    # Integrate a scalar standard normal over [-12,12] at spacing .005.
    mu = (pair[0]-pair[1])/2
    s = np.sum(mu**2) * ab/(1.-ab)
    n = np.linspace(-12., 12., 4801)
    v = np.exp(-2 * np.abs(s[:, None] + np.sqrt(s[:, None])*n))
    return s / mu.size * ((4*v/(1.+v)**2) @ (np.exp(-.5*n*n)*.005/np.sqrt(2*np.pi)))


def demo():
    a = alpha_schedule()
    rows = []
    for distance in (6, 12, 20):
        plans = straight_pair(distance)
        g = analytic_gap(norm_odo(plans), a)
        rows.append(dict(end_separation_m=distance, terminal_x_m=plans[:, -1, 0].tolist(),
                         peak_t=int(g.argmax()), peak_G=round(float(g.max()), 8),
                         G_at_sampling_t={str(t): round(float(g[t]), 8) for t in INFERENCE},
                         G=[round(float(x), 10) for x in g]))
    return dict(source="Synthetic two-plan bank. No vehicle logs, simulator or trained network.",
                metric="Bayes epsilon MSE reduction per coordinate under forward noising",
                setup="Equiprobable +a and -a, 8 m/s initial speed, straight, eight half-second poses.",
                schedule="100-step ReCogDrive cosine. Peaks refer to the forward teacher distribution.",
                sampling_t=list(INFERENCE), rows=rows)


def catalog(ab, limit, draws, seed, source):
    # Reuse the prior log-safe selection and IntentBank API. Private IDs stay private.
    path = HERE.parent / "noisemap19-intent-v2" / "bank_v2.py"
    spec = importlib.util.spec_from_file_location("intent_scan_bank", path)
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    bank, rows = api._bank(), api._manifest()
    selected = api._draw(rows, bank, "train", limit, seed)
    bank_values, logs = [], []
    counts = {"empty": 0, "single": 0, "multi": 0}
    for i in selected:
        data = bank.frame(i, "train", "execution", token=rows[i]["token"])
        n = len(data["bins"])
        counts["empty" if not n else "single" if n == 1 else "multi"] += 1
        if n < 2:
            continue
        result = condition_gap(norm_odo(data["p"]), data["labels"], ab,
                               draws=draws, seed=seed + int(i))
        bank_values.append([r["G"] for r in result["steps"]])
        logs.append(api._log(rows[i]))
    if not logs:
        raise ValueError("No witnessed multi-class scenes in sample")
    x = np.array(bank_values)
    g = np.unique(logs, return_inverse=True)[1].ravel()
    by_log = np.stack([x[g == k].mean(0) for k in range(g.max()+1)])
    mean = by_log.mean(0)
    return dict(source="Private training fold only. Forward corruption, no model calls.",
                prior="Class-balanced, uniform within execution class, no GT fallback",
                selection="Log-balanced randomized prefix, then use multi-witness frames",
                sampled=len(selected), counts=counts, multi_logs=len(by_log), draws=draws, seed=seed,
                schedule=source, alpha_bar=ab.tolist(), G_log_equal=mean.tolist(),
                peak_t=int(mean.argmax()), per_scene_peak_histogram=np.bincount(
                    x.argmax(1), minlength=len(ab)).tolist(),
                G_at_sampling_t={str(t): float(mean[t]) for t in INFERENCE},
                all_zero_frames=int((x.max(1)==0).sum()))


def self_test():
    a = alpha_schedule()
    assert (np.diff(a) < 0).all() and len(a) == 100
    for d, target in zip((6, 12, 20), (5, 12, 20)):
        y = norm_odo(straight_pair(d))
        g = analytic_gap(y, a)
        assert g.argmax() == target and g[99] < g[80] < g[target]
        est = condition_gap(y, [2,3], a, times=[target, 20 if target != 20 else 40],
                            draws=16384, batch=512)
        for row in est["steps"]:
            assert abs(row["G"]-g[row["t"]]) < 6*row["mc_se"]["G"] + 1.e-9
    print("PASS: numeric binary integral vs finite-bank posterior MC, three separations")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    modes = p.add_mutually_exclusive_group(required=True)
    for name in ("demo", "catalog", "self-test"):
        modes.add_argument("--"+name, action="store_true")
    p.add_argument("--limit", type=int, default=256)
    p.add_argument("--draws", type=int, default=128)
    p.add_argument("--seed", type=int, default=1957)
    p.add_argument("--alpha-bar", type=Path)
    p.add_argument("--out", type=Path)
    o = p.parse_args()
    if not __debug__ or o.limit < 1 or o.draws < 1 or o.seed < 0 or (o.alpha_bar and not o.catalog):
        p.error("Use valid budgets, no -O, --alpha-bar only with --catalog")
    if o.self_test:
        self_test()
    else:
        ab = (np.load(o.alpha_bar, allow_pickle=False).astype(float)
              if o.alpha_bar else alpha_schedule())
        if ab.shape != (100,) or not np.all(np.diff(ab) < 0.) or not (0 < ab[-1] < ab[0] < 1):
            p.error("This diagnostic assumes 100 decreasing alpha_bar values and the default DDIM grid")
        report = demo() if o.demo else catalog(ab, o.limit, o.draws, o.seed,
                                               "provided" if o.alpha_bar else "cosine default")
        content = json.dumps(report, indent=2, allow_nan=False)
        if o.out:
            with o.out.open("x") as f:
                print(content, file=f)
        else:
            print(content)
