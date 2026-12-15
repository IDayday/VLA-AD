"""Validate all paired B10 trajectories, calculate preregistered rates and promotion."""

import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.reliable import data
from training.subject import world
from training.subject.report import scored


def ratio(hits, total):
    return {"n": int(hits), "total": total, "rate": hits / total}


def load(paths):
    rows = {}
    ids = set()
    for path in paths:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as stream:
            for r in map(json.loads, stream):
                k = (r["split"], r["model"], r["id"], r["start"])
                if k in rows:
                    raise ValueError(f"Duplicate trace {k}")
                for e in r["events"]:
                    fid = e["response"]["frame_id"]
                    if (
                        fid in ids
                        or e["http_status"] != 200
                        or not 0 <= e["elapsed_ms"] < 2500
                    ):
                        raise ValueError("Bad receipt or request deadline")
                    ids.add(fid)
                rows[k] = r
    return rows


def evaluate(rows, split, model, allow_partial=False):
    sources = world.manifest("blind") if split == "b09" else data.manifest(split)
    photos = [r for r in sources if r["kind"] != "other"]
    selected = {
        (i, start): r
        for (s, m, i, start), r in rows.items()
        if s == split and m == model
    }
    if not selected:
        raise ValueError(f"Missing cohort {split}/{model}")
    counts = Counter()
    by_photo = []
    by_reason = Counter()
    by_side = defaultdict(list)
    by_kind = defaultdict(list)
    for src in photos:
        pid = src["id"]
        box = world.pixel_box(src)
        aspect, poses = world.starts(src)
        part = {
            "id": pid,
            "author": src["author"],
            "source": src["source"],
            "kind": src["kind"],
        }
        for start, view in poses.items():
            if (pid, start) not in selected:
                if allow_partial and start != "full":
                    continue
                raise ValueError(f"Missing {split}/{model}/{pid}/{start}")
            r = selected[(pid, start)]
            if r["author"] != src["author_id"] or r["arm"] != "follow":
                raise ValueError("Source or follow policy mismatch")
            if tuple(r["aspect"]) != aspect:
                raise ValueError("Aspect mismatch")
            for j, e in enumerate(r["events"]):
                if e["signal"] != e["response"].get("direction", "no_guidance"):
                    raise ValueError("Action differs from service response")
                repeated = (
                    j > 0
                    and e["signal"] in ("no_guidance", "hold")
                    and r["events"][j - 1]["signal"] == e["signal"]
                )
                if (j == len(r["events"]) - 1) != (repeated or j == 5):
                    raise ValueError("Unexpected episode termination")
                if (
                    tuple(e["view"]) != tuple(view)
                    or abs(world.visible(box, view) - e["visible"]) > 1e-8
                ):
                    raise ValueError("Geometry mismatch")
                view = (
                    world.move(src["size"], view, e["signal"])
                    if j < len(r["events"]) - 1
                    else view
                )
                if (
                    tuple(e["after"]) != tuple(view)
                    or abs(world.visible(box, view) - e["next_visible"]) > 1e-8
                ):
                    raise ValueError("Camera action mismatch")
            sc = scored(r)
            axis = (
                "full"
                if start == "full"
                else "horizontal"
                if start in ("left", "right")
                else "vertical"
            )
            counts[axis] += 1
            counts[axis + "_ok"] += sc["success"]
            part[axis] = sc["success"]
            if start == "full":
                counts["recut"] += sc["recut"]
                kept = int(sc["success"] and not sc["recut"])
                counts["kept"] += kept
                part.update(recut=sc["recut"], stable_full=kept)
            else:
                by_side[start].append(sc["success"])
                by_kind[src["kind"]].append(sc["success"])
                refused = int(
                    len(r["events"]) >= 2
                    and all(e["signal"] == "no_guidance" for e in r["events"][-2:])
                )
                counts["refused"] += refused
                counts["early_hold"] += sc["early_hold"]
                if refused:
                    by_reason[r["events"][-1]["response"]["reason"]] += 1
                part[axis + "_early_hold"] = sc["early_hold"]
                part[axis + "_refused"] = refused
        if (pid, "jitter") in selected:
            ev = selected[pid, "jitter"]["events"]
            if [tuple(e["view"]) for e in ev] != data.jitter(src):
                raise ValueError("Invalid jitter inputs")
            held = int(all(e["response"].get("direction") == "hold" for e in ev[1:]))
            counts["jitter"] += 1
            counts["steady"] += held
            part["jitter_hold"] = held
        by_photo.append(part)
    n = len(photos)
    out = {
        "photos": n,
        "authors": len({r["author_id"] for r in photos}),
        "kinds": dict(Counter(r["kind"] for r in photos)),
        "full_recut": ratio(counts["recut"], n),
        "full_held": ratio(counts["kept"], n),
    }
    if counts["horizontal"]:
        out.update(
            horizontal=ratio(counts["horizontal_ok"], n),
            vertical=ratio(counts["vertical_ok"], n),
            cut=ratio(counts["horizontal_ok"] + counts["vertical_ok"], 2 * n),
            refused=ratio(counts["refused"], 2 * n),
            early_hold=ratio(counts["early_hold"], 2 * n),
            refusal_reasons=dict(by_reason),
            by_subject={k: ratio(sum(v), len(v)) for k, v in by_kind.items()},
            by_direction={k: ratio(sum(v), len(v)) for k, v in by_side.items()},
        )
    if counts["jitter"]:
        if counts["jitter"] != n:
            raise ValueError("Incomplete jitter cohort")
        out["jitter"] = ratio(counts["steady"], n)
    neg = defaultdict(list)
    for (_, start), r in selected.items():
        if start == "reject":
            neg[r["kind"]].append(r["events"][0]["response"]["status"] == "ok")
    if neg:
        expected_other = {r["id"] for r in sources if r["kind"] == "other"}
        expected = expected_other | {
            f"{s}-{i}" for s in ("low_light", "no_subject") for i in range(8)
        }
        if {i for i, start in selected if start == "reject"} != expected:
            raise ValueError("Incomplete rejection inputs")
        out["negative"] = {g: ratio(sum(x), len(x)) for g, x in neg.items()}
        out["false_accept"] = ratio(
            sum(map(sum, neg.values())), sum(map(len, neg.values()))
        )
    times = sorted(e["elapsed_ms"] for r in selected.values() for e in r["events"])
    out.update(
        frames=len(times),
        max_ms=times[-1],
        p95_ms=times[math.ceil(len(times) * 0.95) - 1],
    )
    return out, by_photo


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--per-original", type=Path)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    rows = load(a.paths)
    report = {}
    table = {}
    first = {}
    for (s, m, i, start), r in rows.items():
        # Follow paths may diverge after the first response. Jitter and rejection inputs never do.
        digest = tuple(
            e["jpeg_sha256"]
            for e in (r["events"] if start in ("jitter", "reject") else r["events"][:1])
        )
        if first.setdefault((s, i, start), digest) != digest:
            raise ValueError("Unpaired JPEG bytes")
    for split, model in sorted({(s, m) for s, m, i, start in rows}):
        metrics, photos = evaluate(rows, split, model, a.partial or split == "b09")
        report[f"{split}/{model}"] = metrics
        for photo in photos:
            entry = table.setdefault(
                (split, photo["id"]),
                {
                    "split": split,
                    **{k: photo[k] for k in ("id", "author", "source", "kind")},
                },
            )
            entry.update(
                {
                    f"{model}_{key}": value
                    for key, value in photo.items()
                    if key not in ("id", "author", "source", "kind")
                }
            )
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    if a.per_original:
        with a.per_original.open("w", newline="") as f:
            keys = list(dict.fromkeys(k for r in table.values() for k in r))
            writer = csv.DictWriter(
                f, fieldnames=keys, restval="NA", delimiter="\t", lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(table.values())


if __name__ == "__main__":
    main()
