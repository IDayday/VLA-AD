"""Pair B04, the agreement rule and an optional learned selector on identical frames."""

import argparse
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from framing.ranking import box_guidance, select_index
from framing.simple_rule import box_iou

DIRECTIONS = ("left", "right", "up", "down", "hold")


def classify(expected, prediction):
    if prediction is None:
        return "no_proposal"
    if prediction == expected:
        return "correct"
    if prediction == "hold":
        return "false_hold"
    if expected == "hold":
        return "unnecessary_move"
    return "wrong_direction"


def paired_frame(row, weights):
    proposals = row["proposals"]
    directions = [box_guidance(box)["direction"] for box, _ in proposals]
    overlaps = [box_iou(box, row["box"]) for box, _ in proposals]
    target = row["direction"]
    if target not in DIRECTIONS:
        raise ValueError(f"Unknown reference direction: {target}")
    scene = row["scene_result"]
    reason = None if "scene" in scene else scene["reason"]
    record = {key: row[key] for key in ("photo", "author", "sequence", "step", "kind", "direction")}
    record.update(reference_box=row["box"], scene_result=scene, candidates=len(proposals),
                  direction_available=target in directions, best_iou=max(overlaps, default=0.0))
    methods = ("baseline", "simple") if weights is None else ("baseline", "simple", "learned")
    record["methods"] = {}
    for method in methods:
        i = select_index(proposals, selector=method, weights=weights if method == "learned" else None)
        direction = directions[i] if i is not None else None
        # The service evaluates scene first; missing composition is low_confidence.
        rejection = reason or ("low_confidence" if i is None else None)
        record["methods"][method] = {
            "index": i, "direction": direction, "outcome": classify(target, direction),
            "iou": overlaps[i] if i is not None else 0.0, "rejection": rejection,
        }
    return record


def ratio(n, d):
    return n / d if d else None


def direction_stats(rows, matches):
    totals = Counter(row["direction"] for row in rows)
    hits = Counter(row["direction"] for row, match in zip(rows, matches, strict=True) if match)
    by_dir = {d: {"correct": hits[d], "total": totals[d], "recall": ratio(hits[d], totals[d])}
              for d in DIRECTIONS}
    # A transform-only subset often covers fewer than five directions.
    macro = None
    if all(totals[d] for d in DIRECTIONS):
        macro = sum(by_dir[d]["recall"] for d in DIRECTIONS) / len(DIRECTIONS)
    return {"correct": sum(hits.values()), "total": len(rows), "by_direction": by_dir, "macro_recall": macro}


def metrics(rows, method):
    predictions = [row["methods"][method] for row in rows]
    outcomes = Counter(p["outcome"] for p in predictions)
    reasons = Counter(p["rejection"] for p in predictions if p["rejection"] is not None)
    visible = len(rows) - sum(reasons.values())
    visible_outcomes = Counter(p["outcome"] for p in predictions if p["rejection"] is None)
    success = direction_stats(rows, [p["outcome"] == "correct" for p in predictions])
    scene_rejections = sum("reason" in row["scene_result"] for row in rows)
    moves = sum(row["direction"] != "hold" for row in rows)
    return {
        **success, "mean_iou": sum(p["iou"] for p in predictions) / len(rows),
        "movement_frames": moves, "false_hold_rate": ratio(outcomes["false_hold"], moves),
        "errors": {k: outcomes[k] for k in ("false_hold", "wrong_direction", "unnecessary_move", "no_proposal")},
        "service": {
            "visible": visible, "rejected": len(rows) - visible, "scene_rejected": scene_rejections,
            "composition_rejected_after_scene": len(rows) - visible - scene_rejections,
            "visible_correct": visible_outcomes["correct"],
            "errors": {k: visible_outcomes[k] for k in ("false_hold", "wrong_direction", "unnecessary_move")},
            "by_reason": dict(sorted(reasons.items())),
        },
    }


def paired_counts(rows, before, after):
    paired = Counter()
    correct_change_per_photo = Counter()
    iou_gain = 0
    for row in rows:
        a, b = row["methods"][before], row["methods"][after]
        matched = a["outcome"] == "correct", b["outcome"] == "correct"
        paired[matched] += 1
        correct_change_per_photo[row["photo"]] += int(matched[1]) - int(matched[0])
        iou_gain += b["iou"] - a["iou"]
    return {
        "both_correct": paired[(True, True)], "rescued": paired[(False, True)],
        "lost": paired[(True, False)], "both_wrong": paired[(False, False)],
        "mean_iou_change": iou_gain / len(rows),
        "photos_by_change_in_correct_frames": {
            "improved": sum(n > 0 for n in correct_change_per_photo.values()),
            "tied": sum(n == 0 for n in correct_change_per_photo.values()),
            "worse": sum(n < 0 for n in correct_change_per_photo.values()),
        },
    }


def aggregate(rows):
    methods = tuple(rows[0]["methods"])
    return {
        "frames": len(rows), "photos": len({r["photo"] for r in rows}),
        "authors": len({r["author"] for r in rows}),
        "sequences": len({(r["photo"], r["sequence"]) for r in rows}),
        "methods": {m: metrics(rows, m) for m in methods},
        "candidate_upper_bound": {
            **direction_stats(rows, [r["direction_available"] for r in rows]),
            # Best achievable IoU and direction need not come from the same box.
            "mean_best_iou": sum(row["best_iou"] for row in rows) / len(rows),
        },
        "pairs": {f"{a}_to_{b}": paired_counts(rows, a, b) for a, b in itertools.combinations(methods, 2)},
    }


def evaluate(rows, weights=None, *, paired_sink=None):
    paired = [paired_frame(row, weights) for row in rows]
    if not paired:
        raise ValueError("Cannot score an empty split")
    if paired_sink is not None:
        for row in paired:
            paired_sink(row)
    report = aggregate(paired)
    by_kind = defaultdict(list)
    for row in paired:
        by_kind[row["kind"]].append(row)
    report["by_kind"] = {kind: aggregate(items) for kind, items in sorted(by_kind.items())}
    return report


def read_rows(path, split):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if any(row["split"] != split for row in rows):
        raise ValueError(f"Input does not belong to the named split: {split}")
    ids = {(r["photo"], r["sequence"], r["step"]) for r in rows}
    if len(ids) != len(rows):
        raise ValueError(f"Duplicate sequence step in {split}")
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for split in ("train", "dev", "blind"):
        cli.add_argument(f"--{split}", type=Path, help="explicit input JSONL of frozen model proposals")
    cli.add_argument("--weights", type=Path, help="optional frozen learned ranker JSON")
    cli.add_argument("--output", type=Path, help="JSON report (default: stdout)")
    cli.add_argument("--pairs", type=Path, help="also write selections and outcomes for each input as JSONL")
    args = cli.parse_args()
    paths = {s: getattr(args, s) for s in ("train", "dev", "blind") if getattr(args, s)}
    if not paths:
        cli.error("supply at least one input split")
    weights = json.loads(args.weights.read_text()) if args.weights else None
    reports = {}
    paired = []
    authors, photos = set(), set()
    for name, path in paths.items():
        rows = read_rows(path, name)
        split_authors = {r["author"] for r in rows}
        split_photos = {r["photo"] for r in rows}
        if (authors & split_authors) or (photos & split_photos):
            raise ValueError(f"Author or original photo overlaps another split: {name}")
        authors.update(split_authors)
        photos.update(split_photos)

        def keep(row):
            paired.append({"split": name, **row})

        reports[name] = evaluate(rows, weights, paired_sink=keep if args.pairs else None)
    if args.pairs:
        with args.pairs.open("w", encoding="utf-8") as stream:
            for row in paired:
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)
    result = json.dumps(reports, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    else:
        print(result)


if __name__ == "__main__":
    main()
