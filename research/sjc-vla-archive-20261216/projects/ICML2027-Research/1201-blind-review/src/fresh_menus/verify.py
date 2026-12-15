"""Audit complete fresh-menu receipts using the frozen cohort and per-row digests."""

import argparse
from collections import Counter
from statistics import median

import numpy as np
from pipeline import COUNTS, META, OUTPUT, ROSTER, SLOTS, WORLDS, check, digest, gate, load


def acceptance(kind, split):
    folder = OUTPUT / kind / split
    body = load(folder / "ACCEPTED.json")
    roster = load(ROSTER)["rows"]
    rows = {r["id"]: r for r in roster if r["split"] == split}
    check(body["status"] == "accepted" and body["n"] == COUNTS[split] and body["roster_sha256"] == digest(ROSTER)
          and set(body["rows_sha256"]) == set(rows), f"Wrong {kind} {split} acceptance population")
    return folder, body, rows


def validate_public(folder, accepted, rows):
    by_case = {}
    for case, row in rows.items():
        path = folder / f"{case}.json"
        value = load(path)
        check(all(value[k] == row[k] for k in META) and digest(path) == accepted["rows_sha256"][case],
              f"Wrong public identity for {case}")
        allowed = {*META, "schema_version", "source", "slot_names", "world_names", "dt_s", "local_paths",
                   "displacement", "eligible", "aliases", "canonical_slots"}
        check(set(value) == allowed and value["slot_names"] == SLOTS and value["world_names"] == list(WORLDS)
              and value["source"]["factual_history"] == row["factual_history"] and value["dt_s"] == .25,
              f"Public schema, time grid or source drift for {case}")
        paths, profiles = np.asarray(value["local_paths"]), np.asarray(value["displacement"])
        aliases = value["aliases"]
        check(paths.shape == (10, 17, 3) and profiles.shape == (6, 17) and np.isfinite(paths).all()
              and np.all(profiles[:, 0] == 0) and signal_changes_ok(profiles)
              and len(value["eligible"]) == len(aliases) == 10 and sorted(set(aliases)) == value["canonical_slots"]
              and all(0 <= a <= i and aliases[a] == a for i, a in enumerate(aliases))
              and np.array_equal(paths[aliases], paths)
              and all(type(v) is bool for v in value["eligible"]), f"Wrong public controls for {case}")
        by_case[case] = value
    return by_case


def signal_changes_ok(profiles):
    return np.isfinite(profiles).all() and np.all(np.diff(profiles, axis=1) >= -1e-10)


def validate_truth(split, public, public_acceptance):
    bound_gate = gate() if split == "test" else None
    folder, truth, rows = acceptance("truth", split)
    check(set(rows) == set(public) and len(truth["runtime"]["devices"]) == 16,
          "Native scoring archive has the wrong cohort or device coverage")
    counters = Counter()
    times = []
    identities = set()
    for case, row in rows.items():
        path = folder / f"{case}.json"
        target = load(path)
        check(all(target[k] == row[k] for k in META) and digest(path) == truth["rows_sha256"][case]
              and target["public_sha256"] == target["source"]["public_sha256"] == public_acceptance["rows_sha256"][case]
              and target["source"]["gate"] == bound_gate, f"Target or blind source changed for {case}")
        bits = np.asarray(target["failure_grid"])
        events = target["native_events"]
        check(bits.shape == (6, 10) and np.isin(bits, (0, 1)).all() and target["all_equal"]
              and bits.tolist() == target["whitebox_failure_grid"] == [[v["bit"] for v in w] for w in events]
              and np.array_equal(bits[:, public[case]["aliases"]], bits), f"Target/geometry mismatch for {case}")
        for world in events:
            for cell in world:
                flags = np.asarray(cell["step_flags"])
                check(flags.shape == (cell["steps"], 4) and 1 <= cell["steps"] <= 16
                      and np.isin(flags, (0, 1)).all() and not flags[:-1].any()
                      and cell["bit"] == int(flags[-1, :3].any() and not flags[-1, 3])
                      and cell["elapsed_s"] >= 0, f"Invalid native clock or flags in {case}")
        check(target["native_calls"] == 60 and target["parity_calls"] == len(target["parity_events"]) == 4,
              f"Incomplete native call denominator for {case}")
        counters["native_calls"] += target["native_calls"]
        counters["parity_calls"] += target["parity_calls"]
        counters["failure_cells"] += int(bits.sum())
        counters["anchors_with_risk_variation"] += int(np.ptp(bits.sum(axis=0)) > 0)
        identities.add(target["native_engine"]["step_sha256"])
        times.append(target["timing_s"]["total"])
    return {**counters, "native_source_sha256": sorted(identities), "median_target_case_s": median(times),
            "truth_acceptance_sha256": digest(folder / "ACCEPTED.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=COUNTS)
    parser.add_argument("--with-truth", action="store_true")
    args = parser.parse_args()
    folder, aggregate, rows = acceptance("public", args.split)
    public = validate_public(folder, aggregate, rows)
    summary = {"split": args.split, "anchors": len(rows), "recordings": len({r["recording"] for r in rows.values()}),
               "slots_per_anchor": dict(Counter(len(r["canonical_slots"]) for r in public.values())),
               "public_acceptance_sha256": digest(folder / "ACCEPTED.json")}
    if args.with_truth:
        summary.update(validate_truth(args.split, public, aggregate))
    import json
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
