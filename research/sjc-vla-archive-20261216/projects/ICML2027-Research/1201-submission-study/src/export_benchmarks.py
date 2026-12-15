"""Export allowlisted, anonymous sufficient statistics from completed study receipts."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import runpy


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reproduction/benchmarks/data"
POLICY_METHODS = ("stock", "memo", "within", "across")
INCREMENTAL_METHODS = ("stock", "prefix_incremental", "across", "prefix_within", "prefix_hybrid")
METRICS = ("score", "no_at_fault_collisions", "drivable_area_compliance", "ego_progress",
           "time_to_collision_within_bound", "comfort", "driving_direction_compliance")
ORACLE_FIELDS = ("total_cells", "geometry_cells", "uncertain_cells", "unique_ordinary_exact_input_cells",
                 "repeated_ordinary_input_cells", "oracle_min_within_action_sources",
                 "oracle_min_across_action_sources", "oracle_extra_sources_possible_to_save")
SLOT_NAMES = [f"{branch}-{i}" for branch, n in (("rl-greedy", 3), ("il-greedy", 3),
              ("rl-sampled-0", 2), ("rl-sampled-1", 2)) for i in range(n)]


class Pending(Exception):
    """The frozen cohort has no complete, accepted output yet."""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def due(path):
    if not path.is_file():
        raise Pending(f"waiting for {path.relative_to(ROOT)}")
    return read(path)


def matched(path, digest):
    require(path.is_file() and sha(path) == digest, f"Receipt integrity failure: {path}")
    return read(path)


def dump(path, data):
    body = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary = path.with_suffix(".pending")
    temporary.write_text(body)
    temporary.replace(path)


def ids(values, prefix):
    # Sorting separately preserves the original cluster order for exact seeded intervals.
    return {value: f"{prefix}{i:03}" for i, value in enumerate(sorted(set(values)), 1)}


def indexed(rows, key):
    result = {row[key]: row for row in rows}
    require(len(result) == len(rows), f"Duplicate {key}")
    return result


def compatible_receipts(folders, cases):
    paths = [p for f in folders for p in sorted(f.glob("????????????????.json"))]
    by_id = {p.stem: p for p in paths}
    require(len(paths) == len(by_id), "Repeated native receipt across shards")
    require(set(by_id) <= set(cases), "Native receipt outside frozen manifest")
    if set(by_id) != set(cases):
        raise Pending(f"waiting for {len(cases) - len(by_id)} frozen recording receipts")
    return by_id


def method_data(receipt, methods, cell_options):
    table = {}
    bits = None
    for name in methods:
        method = receipt["methods"][name]
        lookup = {(v["action"], v["world"]): int(v["bit"]) for v in method["records"]}
        require(len(lookup) == len(method["records"]) and set(lookup) == set(cell_options),
                f"Incomplete native action/world grid for {name}")
        binary = [lookup[cell] for cell in cell_options]
        require(set(binary) <= {0, 1} and (bits is None or bits == binary),
                "Native method labels disagree")
        bits = binary
        table[name] = {k: method[k] for k in ("wall_s", "counts", "parts_s", "work")}
    return bits, table


def nuplan():
    path = ROOT / "inputs/engine-test24-sealed.json"
    cases = indexed(read(path)["scenarios"], "token")
    names = ids((row["recording"] for row in cases.values()), "r")
    require(len(cases) == len(names) == 24, "Incorrect frozen policy cohort")
    folders = [ROOT / f"results/engine-formal-policy-main-{i}-of-2" for i in range(2)]
    receipts = compatible_receipts(folders, cases)
    expected = read(next(iter(receipts.values())))["run"]
    require(expected["manifest_sha256"] == sha(path) and expected["seconds"] == 6.0,
            "nuPlan policy revision differs")
    options = [(a, w) for a in expected["actions"] for w in expected["worlds"]]
    rows = []
    for token in receipts:
        source = cases[token]
        row = read(receipts[token])
        require(row.get("full_geometry_parity") is True and row["run"] == expected and
                row["scenario"] == source and not row["proposal_errors"] and
                set(row["actions"]) == set(expected["actions"]), "Unaccepted policy receipt")
        bits, methods = method_data(row, POLICY_METHODS, options)
        rows.append({"recording": names[source["recording"]], "city": source["city"], "bits": bits,
                     "methods": methods, "oracle": {k: row["oracle"][k] for k in ORACLE_FIELDS},
                     "positive_labels_without_rollout": row["oracle"]["positive_labels_without_rollout"]})
    return {"actions": expected["actions"], "worlds": expected["worlds"], "horizon_s": expected["seconds"],
            "one_means": "qualified",
            "methods": list(POLICY_METHODS), "records": rows}


def smart():
    protocol_path = ROOT / "env/smart-inputs/formal-density12-protocol-r3.json"
    folder = ROOT / "results/smart/formal-density12-r3"
    accept = due(folder / "ACCEPTED.json")
    protocol = read(protocol_path)
    require(accept["status"] == "accepted" and accept["ranks"] == 16 and
            accept["protocol_sha256"] == sha(protocol_path) and protocol["certificate_revision"] == "r3" and
            not accept["unequal_results"], "SMART r3 acceptance is invalid")
    smoke_path = ROOT / "results/smart/dlc-rank-smoke-r3/ACCEPTED.json"
    smoke = matched(smoke_path, accept["smoke_receipt_sha256"])
    require(smoke["status"] == "accepted" and smoke["physical_ranks"] == 16 and
            smoke["certificate_revision"] == "r3" and len(smoke["rank_receipts"]) == 16,
            "Missing accepted SMART 16-rank validation")
    manifest_path = ROOT / protocol["dataset"]
    cases = indexed(matched(manifest_path, protocol["dataset_sha256"])["scenarios"], "token")
    names = ids((r["recording"] for r in cases.values()), "r")
    seeds = {n: i for i, n in enumerate(protocol["draws"], 1)}
    keys = {f"{token}-{seed}" for token in cases for seed in seeds}
    require(len(cases) == len(names) == accept["recordings"] == 12 and len(seeds) == 2 and
            len(keys) == accept["draw_units"] == 24 and set(accept["sources_sha256"]) == keys,
            "SMART recording/draw grid is incomplete")
    rows = []
    for key, hash_value in accept["sources_sha256"].items():
        source = matched(folder / "rows" / f"{key}.json", hash_value)
        case = cases[source["token"]]
        require(key == f"{source['token']}-{source['seed']}" and source["recording"] == case["recording"] and
                source["protocol_sha256"] == accept["protocol_sha256"], "SMART row binding differs")
        horizons = {}
        for horizon in map(str, protocol["horizons_s"]):
            raw = source["horizons"][horizon]
            require(all(raw["matches_exhaustive"].values()), "Unaccepted SMART branch")
            horizons[horizon] = {method: {action: {k: values[k] for k in (
                "outer_loop_s", "fresh_network_calls", "feature_calls", "feature_s",
                "network_s_including_inference_audit", "stop_reason", "stop_tick", "vehicle_contact", "qualified")}
                for action, values in raw["strategies"][method].items()} for method in protocol["strategy_order"]}
        rows.append({"recording": names[source["recording"]], "density": case["density_stratum"],
                     "draw": seeds[source["seed"]], "horizons": horizons,
                     "excluded_actions": sorted(source["errors"])})
    return {"actions": protocol["action_order"], "deployable_actions": protocol["deployable_actions"],
            "methods": protocol["strategy_order"], "horizons_s": protocol["horizons_s"],
            "bootstrap_seed": protocol["stats"]["seed"], "bootstrap_resamples": protocol["stats"]["bootstrap_resamples"],
            "records": sorted(rows, key=lambda r: (r["recording"], r["draw"]))}


def nuscenes():
    folder = ROOT / "results/nuscenes"
    review = due(folder / "native-choice-summary.json")
    public_rows = []
    for split, count in (("development", 6), ("confirmation", 24)):
        path = folder / f"{split}-native-scores.json"
        scores = matched(path, review[f"{split}_scores_sha256"])
        visual = ROOT / f"inputs/nuscenes/{split}-visual.json"
        cases = indexed(read(visual)["cases"], "token")
        raw = indexed(scores["cases"], "token")
        decisions = due(folder / f"{split}-decisions.json")
        require(decisions["scores_sha256"] == sha(path), "nuScenes decision/label mismatch")
        choices = indexed(decisions["cases"], "token")
        require(scores["input_sha256"] == sha(visual) and len(raw) == count and
                set(raw) == set(cases) == set(choices) and scores["external_simulator_queries"] == 0,
                "nuScenes frozen cohort or geometry mismatch")
        names = ids((case["recording"] for case in cases.values()), "d" if split == "development" else "r")
        require(len(names) == count, "nuScenes repeated recording")
        require(all(case["recording"] not in (set() if split == "development" else dev_recordings)
                    for case in cases.values()), "nuScenes development and confirmation overlap")
        if split == "development":
            dev_recordings = set(names)
        for token, score in raw.items():
            case, choice = cases[token], choices[token]
            require(score["log"] == case["recording"] and score["ids"] == choice["ids"] == SLOT_NAMES and
                    score["collision"] == choice["collision"], "nuScenes slot binding differs")
            public_rows.append({"split": split, "recording": names[case["recording"]],
                                "contact": score["collision"], "mobile_contact": score["moving_category_collision"],
                                "consensus_slot": choice["strategy_index"]["geometric_consensus"],
                                "route_slot": choice["strategy_index"]["max_route_progress"],
                                "length_slot": choice["strategy_index"]["max_path_length"],
                                "geometry_predicates": score["geometry_predicates"], "geometry_wall_s": score["runtime_s"]})
    return {"slots": SLOT_NAMES, "frames_per_candidate": 8, "external_simulator_queries": 0, "records": public_rows}


def navsim():
    folder = ROOT / "results/native/navtest-locked"
    accepted = due(folder / "official/ACCEPTED.json")
    lock_path = folder / "policy-selection-lock.json"
    lock = due(lock_path)
    review_path = folder / "student-results.json"
    if review_path.is_file():
        review = read(review_path)
        require(review["policy_lock_sha"] == sha(lock_path) and review["cases"] == 504 and
                review["recordings"] == 36, "NAVSIM published analysis uses another selector lock")
    manifest_path = ROOT / "inputs/native/navtest-fresh/locked.json"
    cases = read(manifest_path)["cases"]
    expected = {c["token"] for c in cases}
    names = ids((c["session"] for c in cases), "r")
    require(accepted["stage"] == "score" and accepted["world_size"] == len(accepted["per_rank"]) == 16 and
            len(cases) == len(expected) == accepted["rows"] == 504 and
            len(names) == 36 and lock["tokens"] == [c["token"] for c in cases] and
            lock["recordings"] == [c["session"] for c in cases] and
            lock["manifest_sha256"] == accepted["manifest"]["sha256"] == sha(manifest_path) and
            set(lock["menus"]) == {"6", "10"}, "NAVSIM frozen scoring or selector cohort differs")
    hashes = {}
    for rank in range(accepted["world_size"]):
        path = folder / "official" / f"rank-{rank:02}.json"
        matching = [v for k, v in accepted["per_rank"].items() if Path(k).name == path.name]
        require(len(matching) == 1, "NAVSIM missing official rank digest")
        for token, digest in matched(path, matching[0])["receipts"].items():
            require(token not in hashes, "Duplicate official NAVSIM anchor")
            hashes[token] = digest
    require(set(hashes) == expected, "NAVSIM official rank grid is incomplete")
    rows = []
    for i, case in enumerate(cases):
        token = case["token"]
        source = matched(folder / "official/rows" / f"{token}.json", hashes[token])
        candidates = source["candidates"]
        require(source["token"] == token and source["prediction_sha256"] == lock["input_sha256"][token] and
                [a["slot"] for a in candidates] == list(range(10)) and
                [a["branch"] for a in candidates] == [name.rsplit("-", 1)[0] for name in SLOT_NAMES],
                "NAVSIM candidate source differs")
        rows.append({"recording": names[case["session"]], "anchor": f"a{i+1:03}",
                     "outcomes": [[a[m] for m in METRICS] for a in source["candidates"]],
                     "selected": {size: {method: slots[i] for method, slots in methods.items()}
                                  for size, methods in lock["menus"].items()}})
    return {"slots": SLOT_NAMES, "metrics": list(METRICS), "menus": [6, 10], "records": rows}


def hug():
    folder = ROOT / "results/cross-acquisition"
    summary = due(folder / "summary.json")
    lock_path = ROOT / "inputs/cross-acquisition/strategy-lock.json"
    lock = matched(lock_path, summary["method_lock_sha256"])
    base = ROOT / "inputs/hug"
    roster_path = base / "roster.json"
    roster = read(roster_path)
    classes = read(base / "recording-classes.json")
    require(classes["roster_sha256"] == sha(roster_path), "HUG reconstruction group lock changed")
    rows = [r for r in roster["rows"] if r["split"] == "confirmation"]
    dev = [r for r in roster["rows"] if r["split"] == "development"]
    require(len(rows) == summary["roads"] == 57 and len(dev) == 16 and
            lock["source"] == [r["id"] for r in dev], "HUG split/selection binding changed")
    logging = {r["id"]: classes["rows"][r["id"]]["recording"] for r in rows + dev}
    names = ids((logging[r["id"]] for r in rows), "r")
    roads = ids((r["group"] for r in rows), "g")
    require(len(names) == summary["recordings"] and len(roads) == len(rows) and
            set(lock["live"]) <= {r["id"] for r in rows}, "HUG recording/road coverage differs")
    method_keys = set(lock["best"].values()) | {"local/lazy", "joint/lazy"}
    scalars = []
    for cohort in rows:
        identifier = cohort["id"]
        name = identifier + ".json"
        source = read(folder / "replay/confirmation" / name)
        qwen = read(ROOT / "results/hug/confirmation" / name)
        alpa = read(ROOT / "results/nuscenes/cross-hug/six-world" / name)
        bits = [([a[i] for i in qwen["alias"]] + b)
                for a, b in zip(qwen["methods"]["exhaustive"]["values"], alpa["values"], strict=True)]
        require(qwen["all_tables_agree"] and alpa["all_white_match"] and len(bits) == 6 and
                source["id"] == alpa["id"] == qwen["id"] == identifier and
                source["group"] == qwen["group"] == alpa["group"] == cohort["group"] and
                qwen["roster_sha256"] == sha(roster_path) and qwen["split"] == "confirmation" and
                [sum(c) for c in zip(*bits)] == source["risk_per_slot"],
                "HUG original feedback table and strategy replay disagree")
        strategies = {}
        for method in sorted(method_keys):
            item = source["decision"][method]
            actual_events = [[int(w), source["first"][a], int(bit)] for w, a, bit in item["events"]]
            require(item["count"] == len(actual_events) and all(bits[w][a] == b for w, a, b in actual_events)
                    and source["first"][item["winner"]] == source["winner"], "Invalid HUG query transcript")
            strategies[method] = {"events": actual_events, "winner": source["first"][item["winner"]],
                                  "budget_slots": {b: source["first"][v["selected"]]
                                                   for b, v in item["anytime"].items()}}
        live = None
        if identifier in lock["live"]:
            native = read(folder / "actual" / name)
            require(native["id"] == identifier, "Wrong actual HUG timing receipt")
            live = {}
            for family, key in lock["best"].items():
                act = native["methods"][family]
                replay = source["decision"][key]
                require(act["events"] == replay["events"] and act["winner"] == replay["winner"],
                        "Native feedback events and strategy replay disagree")
                live[family] = native["public_preparation_s"] + act["wall_s"]
        scalars.append({"recording": names[logging[identifier]], "road": roads[cohort["group"]],
                        "corpus": cohort["dataset"], "bits": bits, "progress_m": source["progress_per_slot"],
                        "canonical_slots": source["first"], "alias_indices": source["alias"],
                        "winner": source["winner"], "queries": strategies,
                        "native_time_s": live})
    return {"worlds": roster["worlds"], "family_slot_counts": {"qwen": 8, "alpamayo": 2},
            "one_means": "failure",
            "fixed_slot": lock["fixed_slot"], "selected_policies": lock["best"], "records": scalars}


def progress():
    folder = ROOT / "results/cross-acquisition"
    source = due(folder / "progress-sensitivity.json")
    base = ROOT / "inputs/hug"
    rows = {r["id"]: r for r in read(base / "roster.json")["rows"] if r["split"] == "confirmation"}
    classes = read(base / "recording-classes.json")["rows"]
    names = ids((classes[r]["recording"] for r in rows), "r")
    roads = ids((r["group"] for r in rows.values()), "g")
    require(len(rows) == 57 and set(source["cases"]) == {"0.0", "0.6", "0.8", "0.9"} and
            sorted(source["training_order"]) == list(range(10)), "Wrong registered HUG progress design")
    observed = {floor: indexed(records, "id") for floor, records in source["cases"].items()}
    require(all(set(cases) == set(rows) for cases in observed.values()), "Partial HUG progress panel")
    result = []
    for identifier, r in rows.items():
        receipt = read(folder / "replay/confirmation" / f"{identifier}.json")
        risk = receipt["risk_per_slot"]
        forward = [max(0., n) for n in receipt["progress_per_slot"]]
        canonical, alias = receipt["first"], receipt["alias"]
        fastest = max(canonical, key=lambda a: forward[a])
        for floor, cases in observed.items():
            eligible = [a for a in canonical if forward[a] >= float(floor) * forward[fastest] - 1e-10]
            found = cases[identifier]
            require(found["eligible_unique"] == len(eligible) and found["fastest"] == fastest and
                    found["winner"] == min(eligible, key=lambda a: (risk[a], -forward[a], a)),
                    "HUG progress eligibility differs from two-family receipt")
        eighth = observed["0.8"][identifier]
        result.append({"recording": names[classes[identifier]["recording"]], "road": roads[r["group"]],
                       "corpus": r["dataset"], "failure_worlds_per_slot": risk, "forward_m_per_slot": forward,
                       "canonical_slots": canonical, "alias_indices": alias,
                       "floor_0_8_queries": {k: eighth[k + "_q"] for k in ("joint", "local")}})
    return {"floors": sorted(map(float, source["cases"])), "world_count": 6,
            "development_fixed_order": source["training_order"], "records": result}


def incremental():
    path = ROOT / "inputs/engine-incremental-density12-sealed.json"
    manifest = read(path)
    cases = indexed(manifest["scenarios"], "token")
    names = ids((r["recording"] for r in cases.values()), "r")
    require(len(cases) == len(names) == 12 and Counter(r["density_stratum"] for r in cases.values()) == manifest["strata"],
            "Incorrect frozen incremental cohort")
    folders = [ROOT / f"results/engine-incremental-formal-{i}" for i in range(2)]
    receipts = compatible_receipts(folders, cases)
    run = read(next(iter(receipts.values())))["run"]
    require(run["manifest_sha256"] == sha(path) and run["seconds"] == 6.0, "Incremental protocol differs")
    options = [(a, w) for a in run["actions"] for w in run["worlds"]]
    records = []
    for token, case in cases.items():
        source_path = receipts[token]
        row = read(source_path)
        require(row.get("exact_full_pose_and_velocity_parity") is True and row["scenario"] == case and
                row["run"] == run and not row["proposal_errors"], "Unaccepted incremental nuPlan recording")
        bits, methods = method_data(row, INCREMENTAL_METHODS, options)
        steps_path = source_path.parent / f"{token}.steps.json.gz"
        require(row["per_step_counters"] == steps_path.name, "Incremental trace attachment is mismatched")
        counter_data = {}
        for method, actions in json.loads(gzip.decompress(steps_path.read_bytes())).items():
            counts = Counter()
            for action in actions:
                key = "first_source" if action["compared_previous_source"] is None else "compared_source"
                counts[f"{key}_worlds"] += 1
                for step in action["steps"]:
                    for label, source in (("changed_actor_steps", "changed_numerical_read_ids"),
                                          ("native_solver_calls", "native_euler_ids"),
                                          ("native_box_rebuilds", "projected_box_rebuild_ids")):
                        counts[f"{key}_{label}"] += len(step[source])
            counter_data[method] = dict(counts)
        records.append({"recording": names[case["recording"]], "density": case["density_stratum"],
                        "actors_t0": case["t0_native_idm_radius_100m_count"], "bits": bits, "methods": methods,
                        "per_step_change_counts": counter_data})
    return {"actions": run["actions"], "worlds": run["worlds"], "horizon_s": run["seconds"],
            "one_means": "qualified",
            "methods": list(INCREMENTAL_METHODS), "records": records}


EXPORTS = {"nuplan-policy": nuplan, "smart-r3": smart, "hug-multimodel": hug, "nuscenes-raw": nuscenes,
           "navsim-native10": navsim, "hug-risk-progress": progress, "nuplan-incremental": incremental}
UNSAFE = re.compile(r"[/\\:@]|(?i:[0-9a-f]{16,})|\b\d{4}[-._]\d{2}[-._]\d{2}\b|^dlc[a-z0-9]{8,}$")


def validate_strings(value):
    """Reject source-like identifiers and secret/address syntax before writing release data."""
    if isinstance(value, dict):
        for key, item in value.items():
            validate_strings(key)
            validate_strings(item)
    elif isinstance(value, list):
        for item in value:
            validate_strings(item)
    elif isinstance(value, str):
        # Slash here is a separator in the public names of the algorithms.
        safe_label = value.replace("/", "-") if re.fullmatch(
            r"(?:local|joint|budget[12])/[A-Za-z0-9_]+", value) else value
        require(not UNSAFE.search(safe_label), f"Possible nonanonymous text in release output: {value}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--require-all", action="store_true", help="return a nonzero status if any frozen panel is pending")
    args = cli.parse_args()
    validators = runpy.run_path(str(OUT.parent / "reproduce.py"))["PANELS"]
    manifest = {}
    verified = {}
    for name, exporter in EXPORTS.items():
        target = OUT / f"{name}.json"
        try:
            data = exporter()
        except Pending as exc:
            require(not target.exists(), f"Previously exported panel has lost evidence: {name}")
            manifest[name] = {"status": "pending"}
            print(f"{name}: {exc}", flush=True)
            continue
        validate_strings(data)
        validators[name](data)
        verified[name] = data
    for name, data in verified.items():
        target = OUT / f"{name}.json"
        dump(target, {"schema_version": 1, "benchmark": name, **data})
        manifest[name] = {"status": "available", "sha256": sha(target), "rows": len(data["records"])}
        print(f"{name}: {len(data['records'])} anonymous rows", flush=True)
    dump(OUT / "manifest.json", {"schema_version": 1, "benchmarks": manifest})
    return 1 if args.require_all and any(v["status"] == "pending" for v in manifest.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
