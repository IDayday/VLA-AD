"""Score-blind collection in the remaining full NAVSIM v1.1 TRAIN recordings."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from time import monotonic

from natural_risk_panel import CLASSES, MANIFEST as PREVIOUS, TRACK_RULE, available, examine
from qwen_cohort import PILOT, QUERIES, SCORING, digest, drive_id, read, write_local

ROOT = PILOT / "results/natural-risk-panel-confirm64"
SALT = "icml27-navsim-natural-risk-attitude-confirm-v2"
SCOUT = ROOT / "screened-inputs.json"
MANIFEST = ROOT / "inputs.json"


def key(domain, *parts):
    return sha256(":".join((SALT, domain, *map(str, parts))).encode()).digest()


def available_drives():
    old = read(PREVIOUS)
    excluded = {r["session"] for r in old["cases"]} | set(old["excluded_NAVTEST_drives"] + old["excluded_TUNE_drives"])
    prior_scenes = {r["scene"] for r in old["cases"]}
    train = read(SCORING)["TRAIN"]
    table = read(QUERIES)
    groups = defaultdict(lambda: defaultdict(list))
    for a in train:
        q = table[a["query"]]
        drive = drive_id(q["log_name"])
        if any(a[k] != q[k] for k in ("token", "log_name")) or "TRAIN" not in q["splits"]:
            raise ValueError("Official TRAIN metadata disagreed")
        if drive not in excluded:
            groups[drive][q["log_name"]].append({"query_id": a["query"], "query": q, "scoring": a})
    if len(groups) != 34:
        raise ValueError("Remaining official population differs from the checked 34-drive census")
    return groups, sorted(excluded), prior_scenes


def scout():
    if SCOUT.exists():
        metadata = read(SCOUT)
        if metadata["source_sha256"][str(PREVIOUS)] != digest(PREVIOUS):
            raise ValueError("Prior risk roster changed during scouting")
        return
    start = monotonic()
    groups, blocked, prior = available_drives()
    sorted_drives = sorted(groups, key=lambda d: (key("drive", d), d))
    found = {}
    audit = {}
    for i, drive in enumerate(sorted_drives, 1):
        candidates = []
        seen = {c: set() for c in CLASSES}
        screened = Counter()
        logs = groups[drive]
        for log in sorted(logs, key=lambda x: (key("log", x), x)):
            for r in sorted(logs[log], key=lambda x: (key("token", x["query"]["token"]), x["query"]["token"])):
                observed = examine(r["query"])
                status = observed["status"]
                screened[status] += 1
                if status != "qualifies" or observed["scene"] in prior:
                    continue
                status = available(r, observed)
                if status != "pass":
                    screened[status] += 1
                    continue
                qualifies = [label for label in CLASSES if observed["qualifying_actors"][label]]
                for label in qualifies:
                    seen[label].add(observed["scene"])
                candidates.append({**r, "scene": observed["scene"], "session": drive, "qualified": qualifies,
                    "screening_targets": {k: observed["qualifying_actors"][k][0] for k in qualifies},
                    "navigation_raw": observed["published_current_navigation"], "history_timestamps_us": observed["history_timestamps_us"],
                    "history_frame_tokens": observed["history_frame_tokens"]})
                if all(len(seen[label]) >= 6 for label in CLASSES):
                    break
            if all(len(seen[label]) >= 6 for label in CLASSES):
                break
        found[drive] = candidates
        audit[drive] = {"inspected": dict(screened), "distinct_qualified_scenes_by_class_in_scanned_prefix":
                        {label: len(v) for label, v in seen.items()}, "qualifying_anchors_retained": len(candidates)}
        print(f"Prior-independent input scout {i}/34 {drive}: {[len(seen[c]) for c in CLASSES]}", flush=True)
    write_local(SCOUT, {"salt": SALT, "phase": "input_only_scout_before_confirmation_roster", "class_names": list(CLASSES),
                       "drives_in_salted_order": sorted_drives, "exclusions": blocked, "drive_audits": audit,
                       "qualified_input_prefix": found, "target_feedback_opened": False, "seconds": monotonic()-start,
                       "source_sha256": {str(p): digest(p) for p in (PREVIOUS, QUERIES, SCORING, Path(__file__))}})
    print(f"Scouted unchanged causal rules across {len(audit)} fresh drives in {monotonic()-start:.2f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("scout",))
    parser.parse_args()
    scout()
