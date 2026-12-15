"""Score complete, paired B08 HTTP trajectories using only replay-side geometry."""

import argparse
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median


MOVES = {"left": (0, -1), "right": (0, 1), "up": (1, -1), "down": (1, 1)}
FLAGS = (
    "reached", "kept_from_first", "confirmed_kept", "confirmed_kept_with_rejection",
    "confirmed_kept_without_rejection", "final_two_aligned", "two_aligned_holds",
    "aligned_move_suggested", "left_alignment", "ever_went_farther", "ended_farther",
    "ever_offset", "false_hold", "ended_false_two_holds", "ever_rejected", "ended_two_rejections",
)
COUNTS = (
    "http_frames", "visible", "rejected", "aligned_frames", "offset_frames", "false_hold_frames",
    "move_suggestions", "aligned_move_suggestions", "aligned_hold_frames", "aligned_rejections",
    "offset_rejections", "toward_suggestions", "reverse_suggestions", "lateral_suggestions",
    "actual_moves", "offset_moves", "effective_offset_moves", "reverse_moves", "lateral_moves",
    "farther_steps", "left_alignment_events", "boundary_blocks",
)


def motion_relative_to_target(direction, position):
    axis, sign = MOVES[direction]
    change = position[axis] * sign
    return "toward" if change < 0 else "reverse" if change > 0 else "lateral"


def score_sequence(row):
    events = row["events"]
    if not events:
        raise ValueError("Empty closed-loop sequence")
    counts, reasons = Counter(), Counter()
    latencies = []
    first = moves_to_first = None
    for index, event in enumerate(events):
        if index != event["step"] or event["http_status"] != 200:
            raise ValueError("Expected ordered successful HTTP observations")
        if index and events[index-1]["next_position"] != event["position"]:
            raise ValueError("Non-contiguous camera path")
        elapsed = event["elapsed_ms"]
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Invalid request duration")
        latencies.append(elapsed)
        response, signal = event["response"], event["signal"]
        rejected = response["status"] == "no_guidance"
        if signal != ("no_guidance" if rejected else response["direction"]):
            raise ValueError("Logged signal disagrees with the HTTP response")
        if rejected:
            reasons[response["reason"]] += 1
        aligned = event["aligned"]
        if aligned and first is None:
            first = index
            moves_to_first = counts["actual_moves"]
        counts["http_frames"] += 1
        counts["rejected" if rejected else "visible"] += 1
        counts["aligned_frames" if aligned else "offset_frames"] += 1
        if signal == "hold":
            counts["aligned_hold_frames" if aligned else "false_hold_frames"] += 1
        elif signal in MOVES:
            counts["move_suggestions"] += 1
            if aligned:
                counts["aligned_move_suggestions"] += 1
            else:
                category = motion_relative_to_target(signal, event["position"])
                counts[f"{category}_suggestions"] += 1
        elif rejected:
            counts["aligned_rejections" if aligned else "offset_rejections"] += 1
        else:
            raise ValueError(f"Unknown direction: {signal}")

        action = event["action"]
        moved = event["position"] != event["next_position"]
        if moved != (action in MOVES) or (moved and row["policy"] == "stay"):
            raise ValueError("Executed camera action disagrees with the recorded positions")
        counts["boundary_blocks"] += bool(event["boundary_blocked"])
        if moved:
            counts["actual_moves"] += 1
            difference = event["next_distance"] - event["distance"]
            counts["farther_steps"] += difference > 1e-9
            if aligned:
                counts["left_alignment_events"] += not event["next_aligned"]
            else:
                counts["offset_moves"] += 1
                counts["effective_offset_moves"] += difference < -1e-9
                category = motion_relative_to_target(action, event["position"])
                if category != "toward":
                    counts[f"{category}_moves"] += 1

    if events[-1]["action"] != "none":
        raise ValueError("The terminal request must observe the final camera position")
    kept = first is not None and all(e["aligned"] for e in events[first:])
    confirmed = kept and len(events) - first >= 2
    rejected_after_first = kept and any(e["signal"] == "no_guidance" for e in events[first:])
    last_two = events[-2:]
    final_two = len(last_two) == 2 and all(e["aligned"] for e in last_two)
    flags = dict(
        reached=first is not None, kept_from_first=kept, confirmed_kept=confirmed,
        confirmed_kept_with_rejection=confirmed and rejected_after_first,
        confirmed_kept_without_rejection=confirmed and not rejected_after_first,
        final_two_aligned=final_two,
        two_aligned_holds=final_two and all(e["signal"] == "hold" for e in last_two),
        aligned_move_suggested=counts["aligned_move_suggestions"] > 0,
        left_alignment=counts["left_alignment_events"] > 0,
        ever_went_farther=counts["farther_steps"] > 0,
        ended_farther=events[-1]["distance"] > events[0]["distance"] + 1e-9,
        ever_offset=counts["offset_frames"] > 0, false_hold=counts["false_hold_frames"] > 0,
        ended_false_two_holds=row["stop_reason"] == "two_holds" and not final_two,
        ever_rejected=bool(reasons), ended_two_rejections=row["stop_reason"] == "two_no_guidance",
    )
    start = events[0]
    return {
        **{k: row[k] for k in ("model", "photo", "author", "start", "aspect", "policy", "stop_reason")},
        "aligned_start": start["aligned"], "first_reach_step": first,
        "moves_to_first_reach": moves_to_first,
        "initial_distance": start["distance"], "final_distance": events[-1]["distance"],
        "counts": {k: counts[k] for k in COUNTS}, "flags": flags,
        "rejections": dict(reasons), "_latencies": latencies,
        "_initial": (start["jpeg_sha256"], start["reference_px"], start["view_px"]),
    }


def distribution(values):
    if not values:
        return {"n": 0, "mean": None, "median": None, "p95": None, "max": None}
    ordered = sorted(values)
    return {"n": len(ordered), "mean": sum(ordered) / len(ordered), "median": median(ordered),
            "p95": ordered[math.ceil(.95 * len(ordered)) - 1], "max": ordered[-1]}


def aggregate(rows):
    events, flags, stops, reasons, latency = Counter(), Counter(), Counter(), Counter(), []
    for row in rows:
        events.update(row["counts"])
        flags.update(row["flags"])
        stops[row["stop_reason"]] += 1
        reasons.update(row["rejections"])
        latency.extend(row["_latencies"])
    def fraction(n, denominator):
        return n / denominator if denominator else None

    return {
        "photos": len({r["photo"] for r in rows}), "sequences": len(rows),
        "events": {k: events[k] for k in COUNTS}, "sequence_counts": {k: flags[k] for k in FLAGS},
        "stop_reasons": dict(stops), "rejection_reasons": dict(reasons),
        "rates": {
            "coverage_per_http_frame": fraction(events["visible"], events["http_frames"]),
            "false_hold_per_offset_frame": fraction(events["false_hold_frames"], events["offset_frames"]),
            "correction_per_offset_move": fraction(events["effective_offset_moves"], events["offset_moves"]),
            "farther_per_executed_move": fraction(events["farther_steps"], events["actual_moves"]),
            "two_aligned_holds_per_sequence": fraction(flags["two_aligned_holds"], len(rows)),
        },
        "moves_per_sequence": distribution([r["counts"]["actual_moves"] for r in rows]),
        "requests_to_first_reach": distribution([r["first_reach_step"] + 1 for r in rows if r["flags"]["reached"]]),
        "moves_to_first_reach": distribution([r["moves_to_first_reach"] for r in rows if r["flags"]["reached"]]),
        "rtt_ms": distribution(latency), "rtt_at_or_over_2500_ms": sum(ms >= 2500 for ms in latency),
    }


def paired(before, after):
    outcomes = {}
    for flag in ("reached", "confirmed_kept", "two_aligned_holds", "left_alignment", "ended_farther", "false_hold"):
        cells = Counter((a["flags"][flag], b["flags"][flag]) for a, b in zip(before, after, strict=True))
        outcomes[flag] = {"both": cells[True, True], "before_only": cells[True, False],
                          "after_only": cells[False, True], "neither": cells[False, False]}
    closer = farther = 0
    for a, b in zip(before, after, strict=True):
        delta = b["final_distance"] - a["final_distance"]
        closer += delta < -1e-9
        farther += delta > 1e-9
    return {"starts": len(before), "outcomes": outcomes,
            "after_final_distance": {"closer": closer, "farther": farther, "equal": len(before)-closer-farther}}


def by_start(rows):
    return {name: aggregate(group) for name, group in (
        ("all", rows), ("aligned", [r for r in rows if r["aligned_start"]]),
        ("offset", [r for r in rows if not r["aligned_start"]]))}


def score_report(rows, manifest=None):
    groups = defaultdict(dict)
    for row in rows:
        key = (row["photo"], row["start"])
        group = groups[(row["model"], row["policy"])]
        if key in group:
            raise ValueError(f"Duplicate start for {row['model']}/{row['policy']}: {key}")
        group[key] = row
    if not groups:
        raise ValueError("No trajectories to compare")
    first = next(iter(groups.values()))
    keys = sorted(first)
    if manifest is not None:
        expected = {(r["id"], s) for r in manifest for s in ("left", "right", "up", "down", "center")}
        if set(keys) != expected:
            raise ValueError("Replay does not cover every manifest photo at all five starts")
    for arm, group in groups.items():
        if arm[1] not in ("follow", "stay") or set(group) != set(keys):
            raise ValueError(f"Unpaired starts: {arm}")
        for key in keys:
            if group[key]["_initial"] != first[key]["_initial"]:
                raise ValueError(f"Different starting JPEG or geometry: {key}")
    models = sorted({model for model, _ in groups})
    for model in models:
        if (model, "follow") not in groups or (model, "stay") not in groups:
            raise ValueError(f"Need both follow and stay for {model}")
    arms = {f"{m}/{p}": by_start(list(g.values())) for (m,p), g in sorted(groups.items())}
    timings = {
        f"{m}/{p}": {aspect: distribution([ms for r in g.values() if r["aspect"] == aspect
                                           for ms in r["_latencies"]])
                      for aspect in sorted({r["aspect"] for r in g.values()})}
        for (m, p), g in sorted(groups.items())
    }
    # Compact per-photo counts preserve denominators and all five starting poses.
    per_photo = {}
    for photo in sorted({k[0] for k in keys}):
        subset = [k for k in keys if k[0] == photo]
        per_photo[str(photo)] = {
            "author": first[subset[0]]["author"],
            "starts": len(subset),
            "arms": {f"{m}/{p}": aggregate([g[k] for k in subset]) for (m,p), g in sorted(groups.items())},
            "follow_vs_stay_final_distance": {
                m: paired([groups[m, "stay"][k] for k in subset],
                          [groups[m, "follow"][k] for k in subset])["after_final_distance"]
                for m in models
            },
        }

    comparisons = {}
    def compare(label, a, b):
        comparisons[label] = {population: paired([a[k] for k in population_keys],
                                                 [b[k] for k in population_keys])
                              for population, population_keys in (
            ("all", keys), ("aligned", [k for k in keys if first[k]["aligned_start"]]),
            ("offset", [k for k in keys if not first[k]["aligned_start"]]))}

    for model in models:
        compare(f"{model}/stay_to_follow", groups[model, "stay"], groups[model, "follow"])
    for a, b in combinations(models, 2):
        for policy in ("follow", "stay"):
            compare(f"{a}_to_{b}/{policy}", groups[a, policy], groups[b, policy])
    return {"photos": len(per_photo), "paired_starts": len(keys), "http_frames": sum(
        r["counts"]["http_frames"] for g in groups.values() for r in g.values()),
        "actual_moves": sum(r["counts"]["actual_moves"] for g in groups.values() for r in g.values()),
        "arms": arms, "rtt_by_aspect_ms": timings, "comparisons": comparisons, "per_photo": per_photo}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequences", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("blind.json"),
                        help="require every listed original at all five starts (default: B06 blind)")
    args = parser.parse_args()
    rows = []
    for path in args.inputs:
        with path.open(encoding="utf-8") as stream:
            rows.extend(score_sequence(json.loads(line)) for line in stream if line.strip())
    report = score_report(rows, json.loads(args.manifest.read_text()))
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if args.sequences is not None:
        with args.sequences.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps({k: v for k, v in row.items() if not k.startswith("_")},
                                        ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
