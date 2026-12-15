"""Paired reconstruction-cluster uncertainty, factorial contrasts, and historical diagonal replay."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics

import numpy as np

TASK = Path(__file__).resolve().parents[2]
BASE = Path("/mnt/workspace/Qwen-Drive/1126-batch1-baseline/work/sdk20-rerun/hugsim-full")
METRICS = ("hdscore", "pdms", "nc", "dac", "ttc", "c", "rc")
NAMES = ("aa", "bb", "ab", "ba")
GEOMETRY = np.array([-.5, .5, -.5, .5])
TIMING = np.array([-.5, .5, .5, -.5])
INTERACTION = np.array([1, 1, -1, -1])


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    t = path.with_suffix(".tmp")
    t.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    t.replace(path)


def paired_estimator(values, keys, samples):
    names = sorted(set(keys))
    groups = {key: np.flatnonzero(np.asarray(keys) == key) for key in names}
    sums = np.stack([values[idx].sum(axis=0) for idx in groups.values()])
    counts = np.array([len(idx) for idx in groups.values()])
    boot = sums[samples].sum(axis=1) / counts[samples].sum(axis=1).reshape((-1,) + (1,)*(values.ndim-1))
    return dict(mean=values.mean(axis=0).tolist(), lo=np.quantile(boot, .025, axis=0).tolist(),
                hi=np.quantile(boot, .975, axis=0).tolist())


def baseline_check(receipts):
    previous = {}
    for file in sorted(BASE.glob("part-*/rank-??/*/eval/acceptance.json")):
        for earlier in read(file)["evidence"]:
            case = earlier["case"]
            key = (case["scenario_id"], case["seed"], case["model"])
            if key in previous:
                raise ValueError(f"Duplicate historical native ego policy {key}")
            previous[key] = earlier
    comparisons = []
    for r in receipts:
        case = r["case"]
        if case["arm"] not in ("aa", "bb"):
            continue
        model = {"aa": "qwen-il", "bb": "qwen-rl"}[case["arm"]]
        saved = previous.get((case["scenario_id"], case["seed"], model))
        if saved is None:
            continue
        score = saved["score"]
        first_file = Path(saved["episode"]) / "inference.jsonl"
        with first_file.open() as trace:
            earlier = json.loads(next(trace))
        now_file = Path(r["episode"]) / "factor-plans.jsonl"
        with now_file.open() as trace:
            now = json.loads(next(trace))
        native_name = "il" if case["arm"] == "aa" else "rl"
        comparisons.append(dict(scenario=case["scenario_id"], arm=case["arm"], seed=case["seed"],
                                first_input_same=earlier["processed_input_sha256"] == now["input_sha256"],
                                first_noise_same=earlier["expert_noise_sha256"] == now["noise_sha256"],
                                first_native_max_abs=float(np.max(np.abs(np.asarray(earlier["native_trajectory"])-now[native_name]))),
                                hd_delta=r["score"]["hdscore"]-score["hdscore"],
                                max_metric_abs=max(abs(r["score"][m]-score[m]) for m in METRICS),
                                frames_equal=r["frames"]==saved["evidence"]["decisions"]))
    return dict(rows=comparisons, n=len(comparisons),
                first_input_same_n=sum(r["first_input_same"] for r in comparisons),
                first_noise_same_n=sum(r["first_noise_same"] for r in comparisons),
                first_native_exact_n=sum(r["first_native_max_abs"]==0 for r in comparisons),
                all_metrics_exact_n=sum(r["max_metric_abs"]==0 for r in comparisons),
                mean_hd_delta=statistics.mean(r["hd_delta"] for r in comparisons) if comparisons else None)


def run(output):
    accepted = read(output / "acceptance.json")
    if not accepted["complete"]:
        raise ValueError("Full acceptance is required")
    receipts = accepted["receipts"]
    grouped = defaultdict(dict)
    for receipt in receipts:
        case = receipt["case"]
        arms = grouped[case["scenario_id"],case["seed"]]
        if case["arm"] in arms:
            raise ValueError("Repeated arm")
        arms[case["arm"]] = receipt
    if any(not set(NAMES).issubset(arms) for arms in grouped.values()):
        raise ValueError("Incomplete 2x2 panel")
    clusters, datasets, first_inputs, first_noise = [], [], [], []
    panel = []
    by_arm = defaultdict(list)
    frame_count, metres = Counter(), defaultdict(list)
    for ids, arms in sorted(grouped.items()):
        case = arms["aa"]["case"]
        clusters.append(case["reconstruction"])
        datasets.append(case["dataset"])
        first_inputs.append(len({r["evidence"]["first_input_sha256"] for r in arms.values()}) == 1)
        first_noise.append(len({r["evidence"]["first_noise_sha256"] for r in arms.values()}) == 1)
        panel.append([[arms[a]["score"][m] for m in METRICS] for a in NAMES])
        for arm, r in arms.items():
            by_arm[arm].append(r["evidence"]["mean_actor_ms"])
            frame_count[arm] += r["frames"]
            with (Path(r["episode"])/"factor-plans.jsonl").open() as trace:
                for line in trace:
                    row = json.loads(line)
                    lengths = row["lengths"]
                    if arm in ("ab","ba","ext_ab","ext_ba"):
                        path, progress = ("il","rl") if arm.endswith("ab") else ("rl","il")
                        hd = 5 if arm.startswith("ext_") else 4
                        metres[arm].append(max(0.0, lengths[progress+"_4s_m"] - lengths[path+f"_{hd}s_m"]))
    nc = len(set(clusters))
    rng = np.random.default_rng(20261202)
    boot = rng.integers(0, nc, (5000,nc))
    panel = np.asarray(panel)
    stats = {}
    for j, metric in enumerate(METRICS):
        y = panel[:,:,j]
        effects = dict(bb_minus_aa=y[:,1]-y[:,0], geometry_B_minus_A=y@GEOMETRY,
                       timing_B_minus_A=y@TIMING, interaction=y@INTERACTION,
                       absolute_interaction=np.abs(y@INTERACTION),
                       ab_minus_aa=y[:,2]-y[:,0], ab_minus_bb=y[:,2]-y[:,1],
                       ba_minus_aa=y[:,3]-y[:,0], ba_minus_bb=y[:,3]-y[:,1])
        stats[metric] = {arm:paired_estimator(y[:,k], clusters, boot) for k,arm in enumerate(NAMES)}
        stats[metric].update({key:paired_estimator(v, clusters, boot) for key,v in effects.items()})
        if not np.allclose(effects["bb_minus_aa"],effects["geometry_B_minus_A"]+effects["timing_B_minus_A"]):
            raise ValueError("Incorrect factorial decomposition")
    summary = dict(episodes=len(receipts), scenarios=len(grouped), reconstructions=nc, datasets=dict(Counter(datasets)),
                   metrics=stats, paired_first_input_equal=sum(first_inputs), paired_first_noise_equal=sum(first_noise),
                   estimator="episode pairs weighted equally; 5000 reconstruction-cluster percentile resamples",
                   frames=dict(frame_count), episode_mean_actor_ms={k:statistics.mean(v) for k,v in by_arm.items()},
                   extrapolation={k:dict(decisions=len(v), positive_fraction=float(np.mean(np.asarray(v)>1e-8)),
                                          mean_metres=float(np.mean(v))) for k,v in metres.items()})
    save(output / "factorial-summary.json", summary)
    history = baseline_check(receipts)
    save(output / "historical-diagonals.json",history)
    print(json.dumps(dict(episodes=summary["episodes"], hdscore=stats["hdscore"], history_pairs=history["n"]), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    args = p.parse_args()
    run(TASK / "logs/hug" / args.run)
