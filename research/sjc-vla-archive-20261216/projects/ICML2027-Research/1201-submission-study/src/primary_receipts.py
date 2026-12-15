"""Audit frozen native HUGSIM and nuPlan outcomes before building the manuscript."""
from collections import Counter

import numpy as np

from hug_audit import boot
from hug_board import BOARD
from study_common import TASK, digest, load, save


def hug():
    inputs = TASK / "inputs/hug"
    classes = load(inputs / "recording-classes.json")["rows"]
    lock = load(inputs / "confirmation-lock.json")
    if lock["roster_sha256"] != digest(BOARD):
        raise ValueError("Changed HUGSIM roster")
    registered = [r for r in load(BOARD)["rows"] if r["split"] == "confirmation"]
    folders = TASK / "results/hug/confirmation"
    if {f.stem for f in folders.glob("*.json")} != {r["id"] for r in registered} or len(registered) != 57:
        raise ValueError("Native HUGSIM roster differs from registration")
    dev_recordings = {m["recording"] for m in classes.values() if m["split"] == "development"}
    cases = []
    for row in registered:
        receipt = load(folders / (row["id"] + ".json"))
        both = receipt["methods"]
        truth = np.asarray(both["exhaustive"]["values"], dtype=int)
        if truth.shape != (6, 8) or not receipt["all_tables_agree"] or any(receipt["disagreements"].values()):
            raise ValueError(f"Incomplete or inconsistent original target on {row['id']}")
        method = {}
        for name, m in both.items():
            events = m["events"]
            positions = {(e["w"], e["a"]) for e in events}
            if not (len(events) == len(positions) == m["n_queries"]) or not np.array_equal(m["values"], truth):
                raise ValueError("Duplicated queries or incorrect inferred table")
            if any(int(e["bit"]) != truth[e["w"], e["a"]] for e in events):
                raise ValueError("A native response differs from exhaustive execution")
            extra = 0
            if name != "exhaustive":
                extra = receipt["route_guard_seconds"]
                extra += receipt["whitebox"]["foreground_seconds"] if name == "given_front" else sum(receipt["teacher_preparation"].values())
            inferred = int(truth.sum() - sum(int(e["bit"]) for e in events))
            method[name] = dict(calls=len(events), inferred_positive=inferred,
                                inferred_negative=truth.size-len(events)-inferred,
                                operation_s=m["operating_s"], with_teacher_s=m["operating_s"]+extra,
                                cold_s=m["operating_s"]+extra+receipt["setup_seconds"])
        record = classes[row["id"]]["recording"]
        cases.append(dict(case=row["id"], group=row["group"], dataset=row["dataset"], recording=record,
                          unseen_recording=record not in dev_recordings, positives=int(truth.sum()), first=int(truth[:, 0].sum()),
                          best=int(truth.sum(0).min()), varying=bool(np.ptp(truth.sum(0))),
                          heterogeneous_worlds=int(np.count_nonzero(np.ptp(truth, axis=1))),
                          eligible=sum(receipt["eligible"]), methods=method,
                          white={k:receipt["whitebox"][k] for k in ("cold_checkpoint_index_seconds", "all_cells_after_index_seconds")}))
    joint, local = lock["joint"], lock["local"]
    paired = {}
    for name in ("calls", "operation_s", "with_teacher_s", "cold_s"):
        paired[name] = {}
        for key, records, unit, equal in (
                ("road", cases, "group", False), ("recording", cases, "recording", False),
                ("equal_recording", cases, "recording", True),
                ("unseen_recording", [r for r in cases if r["unseen_recording"]], "recording", False)):
            a = [r["methods"][joint][name] for r in records]
            b = [r["methods"][local][name] for r in records]
            paired[name][key] = boot(a, b, records, unit, equal)
    totals = {m:{k:sum(r["methods"][m][k] for r in cases) for k in cases[0]["methods"][m]} for m in cases[0]["methods"]}
    return dict(cases=cases, totals=totals, paired=paired, protocols=[digest(BOARD), digest(inputs / "confirmation-lock.json")])


def nuplan():
    manifest = TASK / "inputs/engine-test24-sealed.json"
    roster = {s["token"]:s for s in load(manifest)["scenarios"]}
    root = TASK / "results"
    files = sorted(root.glob("engine-formal-policy-main-*-of-2/????????????????.json"))
    if {p.stem for p in files} != set(roster) or len(files) != 24:
        raise ValueError("Expected the complete nuPlan campaign")
    cases = []
    for p in files:
        x = load(p)
        scene = roster[p.stem]
        methods = x["methods"]
        base = {(e["action"], e["world"]): e["bit"] for e in methods["stock"]["records"]}
        if (x["scenario"]["recording"] != scene["recording"] or x["proposal_errors"]
                or not x["full_geometry_parity"] or len(base) != 42):
            raise ValueError(f"Incomplete nuPlan scene {p.stem}")
        for name, m in methods.items():
            values = {(v["action"], v["world"]):v["bit"] for v in m["records"]}
            if values != base or len(m["records"]) != len(base):
                raise ValueError(f"Native outcomes disagree in {p.stem}/{name}")
        qualifications=sum(map(int, base.values()))
        cases.append(dict(case=p.stem, group=scene["recording"], dataset=scene["city"],
                          passes=qualifications, failures=len(base)-qualifications,
                          times={k:v["wall_s"] for k,v in methods.items()},
                          calls={k:v["counts"]["queried"] for k,v in methods.items()},
                          hindsight={k:x["oracle"][k] for k in ("oracle_min_within_action_sources","oracle_min_across_action_sources")}))
    if len({r["group"] for r in cases}) != 24 or set(Counter(r["dataset"] for r in cases).values()) != {6}:
        raise ValueError("nuPlan recording or four-city stratification changed")
    paired = {k:boot([r[k]["across"] for r in cases], [r[k]["within"] for r in cases], cases) for k in ("calls", "times")}
    return dict(cases=cases, paired_by_city=paired, protocol=digest(manifest))


if __name__ == "__main__":
    output = TASK / "results/primary-native-receipts.json"
    save(output, {"hug":hug(), "nuplan":nuplan()})
    print(output)
