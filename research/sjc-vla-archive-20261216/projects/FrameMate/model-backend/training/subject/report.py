"""Aggregate each original and equally weighted traces; reject missing paired starts."""

import argparse
from collections import defaultdict, Counter
import csv
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.subject.world import COMPLETE, manifest, move, pixel_box, starts, visible


def scored(row):
    e = row["events"]
    if (
        not e
        or len(e) > 6
        or any(t["http_status"] != 200 or t["elapsed_ms"] >= 2500 for t in e)
    ):
        raise ValueError("Invalid HTTP sequence")
    if any(a["after"] != b["view"] for a, b in zip(e, e[1:])):
        raise ValueError("Broken trajectory")
    moves = [t for t in e if t["view"] != t["after"]]
    delta = [t["next_visible"] - t["visible"] for t in moves]
    return dict(
        success=int(
            len(e) >= 2
            and all(t["signal"] == "hold" and t["visible"] >= COMPLETE for t in e[-2:])
        ),
        complete_end=int(e[-1]["visible"] >= COMPLETE),
        ever_complete=int(any(t["visible"] >= COMPLETE for t in e)),
        recut=int(any(t["visible"] >= COMPLETE > t["next_visible"] for t in e)),
        early_hold=int(
            any(t["signal"] == "hold" and t["visible"] < COMPLETE for t in e)
        ),
        rejected=int(any(t["signal"] == "no_guidance" for t in e)),
        visible_start=int(e[0]["signal"] != "no_guidance"),
        frames=len(e),
        refused_frames=sum(t["signal"] == "no_guidance" for t in e),
        steps=len(moves),
        improving=sum(x > 1e-6 for x in delta),
        worsening=sum(x < -1e-6 for x in delta),
        visible_initial=e[0]["visible"],
        visible_final=e[-1]["visible"],
    )


def aggregate(rows):
    totals = Counter()
    times = []
    for r in rows:
        totals.update(scored(r))
        times.extend(t["elapsed_ms"] for t in r["events"])
    for key in ("visible_initial", "visible_final"):
        totals["mean_" + key] = totals.pop(key) / len(rows)
    return dict(
        n=len(rows),
        **totals,
        p95_ms=sorted(times)[math.ceil(0.95 * len(times)) - 1],
        max_ms=max(times),
    )


def build(paths, per_original=None):
    grouped = defaultdict(dict)
    for path in paths:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            slot = grouped[(r["split"], r["model"], r["arm"])]
            key = r["id"], r["start"]
            if key in slot:
                raise ValueError(f"Duplicate trajectory {key}")
            slot[key] = r
    table = []
    first = {}
    result = {}
    for (split, model, arm), slot in grouped.items():
        sources = {r["id"]: r for r in manifest(split)}
        expected = {(r["id"], s) for r in sources.values() for s in starts(r)[1]}
        if set(slot) != expected:
            raise ValueError("Incomplete split")
        for key, r in slot.items():
            source = sources[r["id"]]
            aspect, poses = starts(source)
            events = r["events"]
            if (
                tuple(r["aspect"]) != aspect
                or tuple(events[0]["view"]) != poses[r["start"]]
            ):
                raise ValueError("Camera did not start at the registered crop")
            for index, event in enumerate(events):
                box = pixel_box(source)
                if not math.isclose(
                    event["visible"], visible(box, event["view"]), abs_tol=1e-9
                ):
                    raise ValueError("Incorrect subject visibility in trace")
                if not math.isclose(
                    event["next_visible"], visible(box, event["after"]), abs_tol=1e-9
                ):
                    raise ValueError("Incorrect post-action visibility")
                next_view = event["view"]
                if arm == "follow" and index < len(events) - 1:
                    next_view = move(source["size"], next_view, event["signal"])
                if list(next_view) != event["after"]:
                    raise ValueError("Camera action did not follow its recorded policy")
            initial = r["events"][0]["jpeg_sha256"]
            if first.setdefault((split, key), initial) != initial:
                raise ValueError("Different paired inputs")
        for source in manifest(split):
            traces = [
                scored(r)
                for (image_id, start), r in slot.items()
                if image_id == source["id"] and start != "full"
            ]
            complete = scored(slot[source["id"], "full"])
            table.append(
                dict(
                    split=split,
                    id=source["id"],
                    author=source["author"],
                    kind=source["kind"],
                    source=source["source"],
                    model=model,
                    arm=arm,
                    cut_starts=len(traces),
                    cut_success=sum(t["success"] for t in traces),
                    cut_recut=sum(t["recut"] for t in traces),
                    full_success=complete["success"],
                    full_recut=complete["recut"],
                )
            )
        result["/".join((split, model, arm))] = {
            group: aggregate([r for k, r in slot.items() if (k[1] == "full") == full])
            for group, full in [("cut", False), ("full", True)]
        }
    if per_original:
        with per_original.open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=table[0], delimiter="\t", lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(table)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--output", type=Path)
    p.add_argument("--per-original", type=Path)
    a = p.parse_args()
    data = json.dumps(build(a.paths, a.per_original), indent=2)
    if a.output:
        a.output.write_text(data + "\n")
    else:
        print(data)
