"""Lock the largest balanced fresh confirmation panel and maximize drive diversity."""

from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix, vstack

from natural_risk_panel import CLASSES, CROSS, LEAD, TRACK_RULE, MANIFEST as OLD
from natural_risk_panel_confirm import MANIFEST, ROOT, SALT, SCOUT, key
from qwen_cohort import PILOT, digest, read, write_local

PLAN = PILOT / "notes/natural-risk-panel-confirm64.md"


def select(scout):
    drives = scout["drives_in_salted_order"]
    items = []
    seen = set()
    for d in drives:
        for r in scout["qualified_input_prefix"][d]:
            for label in CLASSES:
                ix = (r["scene"], d, label)
                if label in r["qualified"] and ix not in seen:
                    items.append((r, label))
                    seen.add(ix)
    n = len(items)
    scenes = sorted({r["scene"] for r, _ in items})
    drives_indexes = {d: j for j, d in enumerate(drives)}
    scene_indexes = {s: j for j, s in enumerate(scenes)}
    entries = len(scenes) + 2 * len(drives) + 3
    system = lil_matrix((entries, n+len(drives)), dtype=float)
    lower = np.full(entries, -np.inf)
    upper = np.zeros(entries)
    edge = len(scenes)
    upper[:edge] = 1
    upper[edge:edge+len(drives)] = 3
    class_row = entries - 3
    upper[class_row:class_row+2] = 32
    for i, (row, label) in enumerate(items):
        d = drives_indexes[row["session"]]
        j = CLASSES.index(label)
        system[scene_indexes[row["scene"]], i] = 1
        system[edge+d, i] = 1
        system[edge+len(drives)+d, i] = -1
        system[class_row + j, i] = 1
        system[entries-1, i] = 1 if j == 0 else -1
    lower[entries-1] = 0
    for i in range(len(drives)):
        system[edge+len(drives)+i, n+i] = 1
    constraint = system.tocsr()
    ints = np.ones(n+len(drives), dtype=int)
    box = Bounds(0, 1)
    first = milp(np.r_[-np.ones(n), np.zeros(len(drives))], integrality=ints, bounds=box,
                 constraints=LinearConstraint(constraint, lower, upper))
    if not first.success:
        raise ValueError("Unable to establish the maximum balanced panel size")
    size = round(-first.fun)
    target = np.r_[np.ones(n), np.zeros(len(drives))]
    constr = LinearConstraint(vstack((constraint, target[None]), format="csr"), np.r_[lower, size], np.r_[upper, size])
    ordering_priority = np.arange(n,dtype=float) / max(1, 400*n)
    best = milp(np.r_[ordering_priority, -np.ones(len(drives))], integrality=ints, bounds=box, constraints=constr)
    if not best.success:
        raise ValueError("Cannot maximize drive count in the balanced confirmation board")
    chosen = [items[j] for j in np.flatnonzero(best.x[:n] > .5)]
    return chosen, size, n


def freeze():
    scout = read(SCOUT)
    if scout["target_feedback_opened"] or scout["salt"] != SALT:
        raise ValueError("The fresh selection requires the registered history-only scout")
    opt, expected, association_count = select(scout)
    ordered = sorted(opt, key=lambda item: (key("present", item[0]["query"]["token"]), item[0]["query"]["token"]))
    cases = []
    for i, (r, label) in enumerate(ordered):
        q = r["query"]
        seed = [int.from_bytes(key("seed", q["token"], j)[:4], "big") for j in range(4)]
        if len(set(seed)) != 4:
            raise ValueError("A query received duplicate action seeds")
        target = r["screening_targets"][label]
        exported = {k: r[k] for k in ("scene", "session", "navigation_raw", "history_frame_tokens",
                                   "history_timestamps_us", "query", "scoring", "query_id")}
        cases.append({**exported, "index": i, "action_seeds": seed, "role": "confirm_attitude_prior_independent",
                      "risk_class": label, "screening_target": target})
    classes = Counter(r["risk_class"] for r in cases)
    counts = Counter(r["session"] for r in cases)
    no_overlap = not (set(counts) & set(scout["exclusions"]))
    if (len(cases) != expected or len(cases) != len({r["scene"] for r in cases}) or not no_overlap
            or max(counts.values(), default=0) > 3 or any(classes[k] != expected//2 for k in CLASSES)):
        raise ValueError("Invalid frozen confirmation balance, scope, or group identity")
    record = {"dataset": "NAVSIM v1.1 internal TRAIN target-only", "salt": SALT,
              "limits": {"expected": 64, "per_class": 32, "max_per_session": 3},
              "rules": {CLASSES[0]: LEAD, CLASSES[1]: CROSS, "tracks": TRACK_RULE},
              "counts": {"cases": len(cases), "sessions": len(counts), "class_counts": dict(classes),
                         "maximum_per_drive": max(counts.values(), default=0),
                         "distinct_raw_scenes": len(cases), "qualified_scene_class_options": association_count},
              "eval_drives": sorted(counts), "excluded_full_drives": scout["exclusions"], "raw_truth_opened": False,
              "source_sha256": {str(p):digest(p) for p in (PLAN, SCOUT, OLD, Path(__file__))}, "cases": cases}
    if MANIFEST.exists() and read(MANIFEST) != record:
        raise ValueError("Previously locked confirmation manifest cannot move")
    write_local(MANIFEST, record)
    write_local(ROOT / "drive-lock.json", {"manifest_sha256": digest(MANIFEST), "full_eval_drives": sorted(counts),
                        "distinct_eval_raw_scenes": len(cases), "class_counts": dict(classes),
                        "maximum_per_drive": max(counts.values(), default=0),
                        "source_calibration_uses_old96_drives": True,"official_or_future_labels_opened": False})
    print(record["counts"], flush=True)


if __name__ == "__main__":
    freeze()
