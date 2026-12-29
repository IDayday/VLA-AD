"""Read existing labels and tracked trajectories; export anonymous evidence counts.

This is a semantic research task, not an archive verifier. No model loading,
simulation, file digests, catalog rebuilding, or legacy entrypoints are used.
Historical research folds remain named historical folds, not official splits.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def add(total, values):
    for key, value in values.items():
        if isinstance(value, dict):
            add(total.setdefault(key, {}), value)
        elif isinstance(value, list):
            total[key] = (np.asarray(total.get(key, np.zeros_like(value))) + value).tolist()
        else:
            total[key] = total.get(key, 0) + value


def labels(root, part, parts):
    keys = ("row", "split", "selected", "primary", "shape", "tracked", "mask", "tier")
    a = {k: np.load(root / f"{k}.npy", mmap_mode="r", allow_pickle=False) for k in keys}
    out = {}
    chunk = 131072
    for start in range(part * chunk, len(a["row"]), parts * chunk):
        sl = slice(start, start + chunk)
        rows = a["row"][sl]
        fold = a["split"][rows]
        selected, primary = a["selected"][sl], a["primary"][sl]
        masked = a["mask"][sl] != 0
        for k, name in enumerate(("historical_train", "historical_cal", "historical_eval", "unmapped")):
            hit = fold == k
            eligible = hit & ~masked & (selected >= 0)
            paired = eligible & (primary >= 0)
            cross = np.bincount(primary[paired].astype(int) * 8 + selected[paired], minlength=64).reshape(8, 8)
            proxies = eligible & np.isin(selected, [4, 6])
            counts = dict(unique_candidates=int(hit.sum()), historically_excluded=int((hit & masked).sum()),
                          execution_supervision=int(eligible.sum()),
                          execution_classes=np.bincount(selected[eligible], minlength=8).tolist(),
                          strict_map_classes=np.bincount(primary[hit & ~masked & (primary >= 0)], minlength=8).tolist(),
                          execution_vs_strict_map=cross.tolist(),
                          lateral_proxy_candidates=int(proxies.sum()),
                          lateral_proxy_without_strict_map=int((proxies & (primary < 0)).sum()),
                          lateral_proxy_with_matching_map=int((proxies & (primary == selected)).sum()),
                          plan_vs_tracked_geometry_different=int((eligible & (a["shape"][sl] != a["tracked"][sl])).sum()),
                          conditional_only_map=int((hit & ((a["tier"][sl] & 2) != 0) & ((a["tier"][sl] & 1) == 0)).sum()))
            add(out.setdefault(name, {}), counts)
    return out


def tracked(root, part, parts):
    out = {}
    split = np.load(root / "split.npy", mmap_mode="r", allow_pickle=False)
    row = np.load(root / "row.npy", mmap_mode="r", allow_pickle=False)
    plans = np.load(root / "plan.npy", mmap_mode="r", allow_pickle=False)
    files = sorted((root / "execution").glob("*.npz"))[part::parts]
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            group, trajectory, kept = z["group"], z["track"], z["kept"]
            fold = split[row[group]]
            # The eight poses are local rear-axle positions at .5,...,4 seconds.
            positions = np.concatenate((np.zeros((len(trajectory), 1, 2)), trajectory[..., :2]), axis=1)
            speed = np.linalg.norm(np.diff(positions, axis=1), axis=-1) / .5
            delta = np.median(speed[:, -2:], axis=1) - np.median(speed[:, :2], axis=1)
            finite = np.isfinite(trajectory).all((1, 2))
            error = np.linalg.norm(trajectory[..., :2] - plans[group, :, :2], axis=-1)
            for k, name in enumerate(("historical_train", "historical_cal", "historical_eval", "unmapped")):
                hit = (fold == k) & kept
                usable = hit & finite
                lab = z["executed"]
                # Independent 2-Hz pose-speed evidence. Never call it state velocity
                # or map truth; threshold middle bands remain unknown.
                slow_yes = np.quantile(speed, .9, axis=1) <= 1.5
                slow_no = np.quantile(speed, .9, axis=1) >= 2.
                accel_yes, accel_no = delta >= 1.5, delta <= 1.
                decel_yes, decel_no = delta <= -1.5, delta >= -1.
                counts = dict(cached_records=int((fold == k).sum()), selected_records=int(hit.sum()),
                              pose_speed_records=int(usable.sum()), missing_state_velocity_records=int(hit.sum()),
                              position_following_error_sum_m=float(error[usable].sum()),
                              position_following_error_points=int(usable.sum()) * 8,
                              speed_change_sum_mps=float(delta[usable].sum()),
                              independent_pose_speed={})
                for request, yes, no in [(0, slow_yes, slow_no), (2, accel_yes, accel_no), (3, decel_yes, decel_no)]:
                    requested = usable & (lab == request)
                    counts["independent_pose_speed"][str(request)] = dict(
                        records=int(requested.sum()), compatible=int((requested & yes).sum()),
                        incompatible=int((requested & no).sum()), unknown=int((requested & ~yes & ~no).sum()))
                add(out.setdefault(name, {}), counts)
    return out


def work(args):
    root, out, part, parts = args
    target = out / "private" / "review" / f"part-{part:02d}.json"
    if target.exists():
        return part, json.loads(target.read_text())
    result = dict(label_evidence=labels(root, part, parts), trajectory_evidence=tracked(root, part, parts))
    atomic(target, result)
    return part, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    start = time.time()
    aggregate = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for part, result in pool.map(work, [(args.labels, args.out, n, args.workers) for n in range(args.workers)]):
            add(aggregate, result)
            print("REVIEW_PART_DONE", part, flush=True)
    result = dict(schema="r39-existing-candidate-semantic-evidence-v1", status="completed",
                  workers=args.workers, elapsed_seconds=time.time() - start, **aggregate,
                  limitations=["Historical fold counts are not an official new-training split.",
                               "Map-label disagreement is not a measured annotation error rate.",
                               "Legacy execution labels 4/6 are lateral-shape proxies.",
                               "Pose-derived speed at 2 Hz is not simulator state velocity.",
                               "No lane adjacency, crossing permission, right-of-way or interaction truth is inferred.",
                               "Full-state independent map/traffic replay and reviewed labels remain necessary."])
    atomic(args.out / "public" / "semantic-evidence.json", result)
    print("REVIEW_COMPLETED", flush=True)


if __name__ == "__main__":
    main()
