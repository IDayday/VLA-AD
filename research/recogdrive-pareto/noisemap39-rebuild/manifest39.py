"""Create private observation rosters from existing metadata and official log lists.

No image, feature, model, or simulation cache is regenerated. Historical SJC
TRAIN/TUNE assignments are not reused as official NAVSIM train/validation.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from review39 import atomic


def log_lists(path):
    result = {}
    current = None
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if line in ("train_logs:", "val_logs:", "test_logs:"):
            current = line[:-1]
            result[current] = set()
        elif current and line.startswith("- "):
            result[current].add(line[2:].strip("'\""))
        elif line and not line.startswith("#") and not line.startswith("-"):
            current = None
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()
    rows = json.loads((args.bank / ("meta/test_s0.json" if args.test_only else "meta/train103.json")).read_text())
    observations = json.loads(args.observations.read_text())["rows"]
    by_token = {r["token"]: r for r in observations}
    splits = log_lists(args.split)
    rosters = {"test": []} if args.test_only else {"train": [], "val": []}
    excluded = Counter()
    for index, row in enumerate(rows):
        observation = by_token.get(row["token"])
        if observation is None:
            excluded["missing_observation_metadata"] += 1
            continue
        log = row["log"]
        split = ("test" if log in splits.get("test_logs", ()) else None) if args.test_only else (
            "train" if log in splits.get("train_logs", ()) else "val" if log in splits.get("val_logs", ()) else None)
        if split is None:
            excluded["outside_official_train_val_logs"] += 1
            continue
        rosters[split].append(dict(row=index, raw_path=observation["raw_path"],
                                  frame_index=observation["frame_index"], sensor_root=observation["sensor_root"]))
    for split, roster in rosters.items():
        atomic(args.out / "private" / "rosters" / f"{split}.json", roster)
    summary = dict(schema="r39-observation-rosters-v1", scene_rows=len(rows),
                   official_log_counts={k: len(v) for k, v in splits.items()},
                   scene_counts={k: len(v) for k, v in rosters.items()}, exclusions=dict(excluded),
                   images_read=0, feature_extractions=0, model_calls=0)
    atomic(args.out / "public" / ("test-observation-roster.json" if args.test_only else "observation-rosters.json"), summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
