"""Measure projected overlap with recorded vehicles at native training frames."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

import camera
from event_motion import actor_pose
from geometry import Scene
from prepare import TASK, digest, lines, read, write


def covered(target, box):
    lower = np.maximum(target[:2], box[:2])
    upper = np.minimum(target[2:], box[2:])
    return float(np.maximum(0, upper - lower).prod() / (target[2:] - target[:2]).prod())


def camera_overlap(scene, sample, view, replaced):
    name = view["camera"]
    metadata = read(TASK / "data/staged" / sample / f"{name}.json")
    frames = view["frames"]
    captures = np.asarray(metadata["capture_us"])[frames]
    seconds = (captures - scene.time_us) / 1e6
    targets = np.asarray(metadata["projection_xyxy"][view["target_index"]])[frames]
    calibration = dict(capture_us=captures, transforms=np.asarray(metadata["transforms"])[frames],
                       k=np.asarray(metadata["k"]), distortion=np.asarray(metadata["distortion"]))
    vehicles = []
    for token, (poses, valid, category) in scene.background(seconds).items():
        if token in replaced or category != "vehicle" or not valid.any():
            continue
        length, width = np.median(poses[valid, 3:5], axis=0)
        height = 1.7 if length < 5.5 else 2.7
        knots = np.column_stack((seconds, poses[:, :3]))
        geometry = dict(size=[length, width, height], motion="waypoints", waypoints=knots)
        vehicles.append((token, valid, geometry))
    projected = camera.regions_for_case(scene, {name: calibration},
                                        [geometry for _, _, geometry in vehicles])[name]
    evidence = []
    for i, frame in enumerate(frames):
        fraction, track = max(
            ((covered(targets[i], boxes[i]), item[0]) for item, boxes in zip(vehicles, projected)
             if item[1][i] and boxes[i][2] > boxes[i][0]), default=(0.0, None))
        evidence.append(dict(frame=frame, covered=round(fraction, 4), track=track))
    return evidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("draft", type=Path)
    parser.add_argument("--categories", nargs="+")
    args = parser.parse_args()
    camera.actor_pose = actor_pose
    root = args.draft
    manifest = root / "episodes.jsonl"
    inputs = {row["sample_id"]: row for row in lines(manifest)}
    cases = sorted(read(root / "labels.json"), key=lambda row: (row["log"], row["index"]))
    rows = []
    for case in cases:
        sid = case["sample_id"]
        row = inputs[sid]
        if args.categories and row["category"] not in args.categories:
            continue
        scene = Scene(case["log"], case["index"])
        replaced = {actor["recorded_track_id"] for actor in case["actors"] if "recorded_track_id" in actor}
        views = {view["camera"]: camera_overlap(scene, sid, view, replaced) for view in row["views"]}
        severe = any(sum(frame["covered"] >= .50 for frame in frames) >= 2 for frames in views.values())
        rows.append(dict(sample_id=sid, category=row["category"], decision="CHECK" if severe else "PASS",
                         views=views))
    counts = Counter(row["decision"] for row in rows)
    write(root / "traffic-overlap.json", dict(status="PASS", manifest_sha256=digest(manifest),
                                             labels_sha256=digest(root / "labels.json"), counts=counts, rows=rows))
    print("TRAFFIC_OVERLAP", root, counts, flush=True)


if __name__ == "__main__":
    main()
