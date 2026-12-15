"""Score paired Waymo validation predictions using the frozen official RFS implementation."""

import argparse
from collections import Counter
from itertools import groupby
import sys

import numpy as np

from common import ARMS, FREEZE, MOTION_ARMS, OUT, RUNTIME, TEAM, bind, once, read, sha

sys.path.append(str(TEAM))
from score import evaluate, export
from waymo_open_dataset.protos import end_to_end_driving_submission_pb2 as pb


GRID = np.arange(1, 21) * .25
EXPERT = np.arange(1, 65) * .1
HEAD = np.arange(1, 9) * .5
REFERENCE = "expert-native-5s"
COMPARISONS = ("original", "teacher-native-soft-mix", "expert", "six-components")


def interpolate(xy, clocks, grid):
    if len(xy) != len(clocks) or not np.isfinite(xy).all() or grid[-1] > clocks[-1]:
        raise ValueError("Invalid interpolation inputs or extrapolation requested")
    return np.column_stack([np.interp(grid, [0, *clocks], [0, *axis]) for axis in xy.T])


def waypoints(raw, times):
    if raw.shape != (len(times), 3):
        raise ValueError("Invalid raw native trajectory shape")
    return interpolate(raw[:, :2], times, np.arange(1, 9) * .5)


def pad_to_five(points):
    # The common tail is exactly the velocity over the final 0.5 seconds.
    tail = points[-1] - points[-2]
    anchors = np.vstack((points, points[-1] + tail, points[-1] + 2 * tail))
    return interpolate(anchors, np.arange(1, 11) * .5, GRID)


def round_trip(predictions, output):
    export(predictions, output)
    result = pb.E2EDChallengeSubmission.FromString(output.read_bytes()).predictions
    if len(result) != len(predictions) or {p.frame_name for p in result} != set(predictions):
        raise ValueError("Waymo submission protobuf coverage differs")
    return {p.frame_name: np.column_stack((p.trajectory.pos_x, p.trajectory.pos_y)).tolist() for p in result}


def short_scores(predictions, labels):
    scores = {}
    for key, xy in predictions.items():
        label = labels[key]
        ref = np.asarray(label["references"][int(np.argmax(label["scores"]))], dtype=np.float64)
        reference = ref[np.minimum(np.arange(16), len(ref) - 1)]
        distance = np.linalg.norm(xy - reference, axis=-1)
        scores[key] = {"ade_3s_m": float(distance[:12].mean()), "ade_4s_m": float(distance.mean()),
                       "fde_4s_m": float(distance[-1])}
    return scores


def combine(values, groups):
    rows = [values[key] for _, keys in groups.items() for key in keys]
    macro = np.mean([np.mean([values[key]["rfs"] for key in keys]) for keys in groups.values()])
    return {"count": len(rows), "rfs_overall": float(macro), "spotlight_rfs": None,
            "rfs_frame_mean": float(np.mean([r["rfs"] for r in rows])),
            "ade_3s_m": float(np.mean([r["ade_3s_m"] for r in rows])),
            "ade_5s_m": float(np.mean([r["ade_5s_m"] for r in rows])),
            "category_rfs": {category: float(np.mean([values[key]["rfs"] for key in keys]))
                             for category, keys in groups.items()}}


def paired_intervals(rows, groups, full):
    rng = np.random.default_rng(20261204)
    estimates = {arm: {"mean": [], "bootstrap": []} for arm in COMPARISONS if arm in rows}
    for keys in groups.values():
        scene = lambda key: key.rsplit("-", 1)[0]
        clusters = [list(ids) for _, ids in groupby(sorted(keys), key=scene)]
        ns = np.array([len(ids) for ids in clusters])
        indices = rng.integers(0, len(ns), size=(5000 if full else 0, len(ns)))
        boot_sizes = ns[indices].sum(axis=1)
        for arm, outcome in estimates.items():
            effects = np.array([sum(rows["native-soft-mix"][key]["rfs"] - rows[arm][key]["rfs"]
                                    for key in ids) for ids in clusters])
            outcome["mean"].append(effects.sum() / ns.sum())
            outcome["bootstrap"].append(effects[indices].sum(axis=1) / boot_sizes)
    return {arm: {"main_minus_comparator": float(np.mean(data["mean"])),
                  "ci95": (np.quantile(np.mean(data["bootstrap"], axis=0), [.025, .975]).tolist()
                           if full else None)}
            for arm, data in estimates.items()}


def evaluate_profile(profile):
    config = read(FREEZE)
    full = profile == "dlc"
    selected = config["targets"] if full else config["smoke"]
    out = OUT / profile
    if full and read(out / "predictions-complete.json")["freeze_sha256"] != sha(FREEZE):
        raise ValueError("Formal prediction receipt has the wrong freeze")
    label_file = RUNTIME / "labels.json"
    if bind(label_file) not in config["sources"]:
        raise ValueError("Observed reference labels changed after freeze")
    official_labels = read(label_file)
    observations = read(RUNTIME / "manifest.json")
    actual = sorted(p.stem for p in (out / "frames").glob("*.json"))
    if actual != sorted(selected):
        raise ValueError("Expected exactly the preregistered target frames")
    labels = {key: official_labels[key] for key in selected}
    if len(labels) != len(selected) or any(row["category"] == "Spotlight" for row in labels.values()):
        raise ValueError("Unexpected evaluation population or Spotlight labels")
    before, normalized = {}, {}
    roundtrip, raw = {}, {}
    for key in selected:
        filename = out / "frames" / f"{key}.json"
        evidence = read(filename)
        image = observations["observations"][key]
        allowed_offsets = set(image["nominal_capture_offsets_us"])
        if (evidence["frame_name"] != key or evidence["freeze_sha256"] != sha(FREEZE)
                or evidence["input_sha256"] != image["input"]["sha256"]
                or set(evidence["trajectories"]) != set(ARMS)
                or Counter(evidence["camera_indices"]) != {0: 3, 1: 5, 2: 3, 3: 3, 5: 3, 6: 5}
                or len(evidence["capture_offsets_us"]) != 22
                or set(evidence["capture_offsets_us"]) - allowed_offsets
                or set(evidence["selected_slots"]) != set(MOTION_ARMS)
                or any(not 0 <= slot < 64 for slot in evidence["selected_slots"].values())):
            raise ValueError(f"Invalid paired worker evidence: {key}")
        raw[key] = evidence["trajectories"]
        for arm, trajectory in evidence["trajectories"].items():
            native = np.asarray(trajectory, dtype=np.float64)
            times = EXPERT if arm == "expert" else HEAD
            common = waypoints(native, times)
            before.setdefault(arm, {})[key] = interpolate(common, HEAD, GRID[:16])
            normalized.setdefault(arm, {})[key] = pad_to_five(common).tolist()
            if arm == "expert":
                normalized.setdefault(REFERENCE, {})[key] = interpolate(native[:, :2], EXPERT, GRID).tolist()
    native_rows, short = {}, {}
    for arm, predictions in normalized.items():
        submissions = out / "predictions"
        submissions.mkdir(exist_ok=True)
        pb_file = submissions / f"{arm}.pb"
        restored = round_trip(predictions, pb_file)
        roundtrip[arm] = bind(pb_file)
        values = evaluate(restored, labels)["frames"]
        native_rows[arm] = {row["frame_name"]: row for row in values}
        if arm in before:
            short[arm] = short_scores(before[arm], official_labels)

    population = {"paired": selected}
    if full:
        population["complete_history_only"] = [key for key in selected if key not in config["padding_targets"]]
    results = {}
    for label, keys in population.items():
        groups = {}
        for key in keys:
            groups.setdefault(labels[key]["category"], []).append(key)
        summaries = {arm: combine(rows, groups) for arm, rows in native_rows.items()}
        for arm, rows in short.items():
            summaries[arm]["common_4s"] = {
                metric: float(np.mean([rows[key][metric] for key in keys])) for metric in next(iter(rows.values()))}
        results[label] = {"frames": len(keys), "sequences": len({key.rsplit("-", 1)[0] for key in keys}),
                          "category_counts": {name: len(values) for name, values in groups.items()},
                          "arms": summaries, "paired_rfs_delta": paired_intervals(native_rows, groups, full)}
    parity = {}
    if full:
        for key in config["smoke"]:
            dsw = read(OUT / "dsw/frames" / f"{key}.json")
            parity[key] = {arm: float(np.max(np.linalg.norm(
                np.asarray(raw[key][arm])[:, :2] - np.asarray(dsw["trajectories"][arm])[:, :2], axis=-1)))
                for arm in ARMS}
        if any(value > .03 for row in parity.values() for value in row.values()):
            raise ValueError(f"DSW and DLC trajectory drift exceeds 3 cm: {parity}")

    once(out / "row-scores.json", {"rfs": native_rows, "common_4s": short})
    result = {"status": ("WOD_E2E_PAIRED_ADAPTED_VALIDATION_ACCEPTED" if full else "WOD_E2E_DSW_SMOKE_ACCEPTED"),
              "freeze_sha256": sha(FREEZE), "score_revision": (TEAM / "runtime/waymo-revision").read_text().strip(),
              "expert_native_reference": REFERENCE, "coverage": observations["availability"],
              "results": results, "dsw_dlc_max_xy_drift_m": parity, "protobufs": roundtrip,
              "row_scores": bind(out / "row-scores.json"), "spotlight": "NA: no labels in official validation categories",
              "common_5s": "all arms use a 1s constant-velocity extension from the final 0.5s of common plans"}
    once(out / "accepted.json", result)
    print(result["status"], len(selected), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("dsw", "dlc"))
    args = parser.parse_args()
    evaluate_profile(args.profile)
