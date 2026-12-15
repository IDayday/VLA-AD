"""Evaluate a causal braking-language clock cap on frozen NAVSIM panels."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import fcntl
import gzip
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import sys
from time import monotonic

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/projection")]
import score_main as projection
from inputs_v1 import BINDING, SEEDS, digest, file_bytes, finite_plan, read_json, retry
from policy import ARMS, PREFIXES, SHUFFLE_SALT, SPEED_BIN_EDGES, bank, flags_by_speed, prefix

CONTRASTS = (("all_cap", "anchored"), ("text_gate", "anchored"), ("kinematic_gate", "anchored"),
             ("shuffled_text", "anchored"), ("text_gate", "shuffled_text"), ("text_gate", "kinematic_gate"),
             ("text_gate", "all_cap"), ("text_gate", "bb"), ("text_gate", "aa"))
OUTCOMES = ("score", "no_at_fault_collisions", "time_to_collision_within_bound", "ego_progress",
            "two_frame_extended_comfort")


def prepare(job):
    group, seed = job
    binary = file_bytes(group["qwen_path"])
    if digest(binary) != group["qwen_sha256"]:
        raise ValueError(f"Trajectory receipt changed at {group['qwen_path']}")
    cases = {r["query"]: r for r in group["rows"]}
    values = {}
    for line in gzip.decompress(binary).splitlines():
        row = json.loads(line)
        key = row["query"], row["model"]
        if key[0] not in cases or row["seed"] != seed:
            continue
        case = cases[key[0]]
        submitted = finite_plan(row["submitted_trajectory"])
        if (key in values or (row["token"], row["log_name"], row["action_seed"]) != (case["token"], case["log_name"], seed)
                or (row["source_hz"], row["submitted_hz"]) != (10, 2)
                or not np.array_equal(submitted, finite_plan(row["native_trajectory"], 50)[4:40:5])):
            raise ValueError(f"Inconsistent paired prediction for {key}")
        values[key] = submitted, row
    result = {}
    for query, case in cases.items():
        a, il = values[query, "il"]
        b, rl = values[query, "rl"]
        for name in ("processed_input_sha256", "expert_noise_sha256", "generated_token_ids"):
            if il[name] != rl[name]:
                raise ValueError(f"Head pair differs in {name} for {query}")
        twist, observed = projection.observed_twist(case)
        if observed["anchor_timestamp_us"] != int(rl["timestamp_us"]):
            raise ValueError(f"Archived heading and current observed anchor differ for {query}")
        text = rl["reasoning"]
        result[case["token"]] = {"a": a, "b": b, "twist": twist, "observed": observed, "text": text,
                                 "match": prefix(text), "ego_speed": float(np.linalg.norm(twist[:2])),
                                 "archive_sample_ids": [il["sample_id"], rl["sample_id"]]}
    return result


def score_group(group, output, run_hash, version, split, seed):
    started = monotonic()
    path, in_path, mark_path = projection.paths(output, group)
    identity = {"run_hash": run_hash, "tokens": [r["token"] for r in group["rows"]], "source": group["qwen_sha256"]}
    if mark_path.exists():
        mark = read_json(mark_path)
        if (mark["identity"] != identity or mark["score_sha256"] != digest(file_bytes(path)) or
                mark["input_sha256"] != digest(file_bytes(in_path))):
            raise ValueError(f"Yield checkpoint changed at {mark_path}")
        return len(identity["tokens"]), mark["calls"]
    scores, inputs, calls = [], [], 0
    for case in group["rows"]:
        token = case["token"]
        entry = metadata[token]
        plans, distances = bank(entry["a"], entry["b"], entry["twist"], entry["match"] is not None, token in shuffled)
        if tuple(plans) != ARMS or not np.array_equal(plans["aa"], entry["a"]) or not np.array_equal(plans["bb"], entry["b"]):
            raise ValueError(f"Unmatched native controls at {token}")
        unique = {}
        indices = [unique.setdefault(np.ascontiguousarray(finite_plan(plans[arm])).tobytes(), len(unique)) for arm in ARMS]
        targets = {"token": token, "candidate_count": 1, "model": "yield_cap", "seeds": range(len(unique)),
                   "plans": [np.frombuffer(key).reshape(8, 3) for key in unique]}
        if version == 1:
            rows = retry(lambda: projection.v1.score_case(1, dict(case, metric_cache=case["cache_v1"]), targets,
                                                         projection.v1.settings))
        else:
            rows = retry(lambda: projection.v2.score_case(2, dict(case, navhard=split == "NAVHARD"), targets,
                                                         projection.v2.settings))
        scores.extend(dict(rows[idx], arm=arm, seed=seed, log_id=case["log_name"]) for arm, idx in zip(ARMS, indices, strict=True))
        calls += len(unique)
        inputs.append(projection.v1.encode({"token": token, "log_id": case["log_name"], "affirmed_prefix": entry["match"],
                     "reasoning": entry["text"], "observed": entry["observed"], "archive_source": str(group["qwen_path"]),
                     "archive_sample_ids": entry["archive_sample_ids"], **distances}))
    payload = gzip.compress(pickle.dumps(scores, protocol=5), compresslevel=1, mtime=0)
    input_payload = gzip.compress(b"".join(inputs), compresslevel=3, mtime=0)
    projection.v1.atomic_bytes(path, payload)
    projection.v1.atomic_bytes(in_path, input_payload)
    projection.v1.atomic_bytes(mark_path, projection.v1.encode(dict(identity=identity, calls=calls, seconds=monotonic()-started,
                        score_sha256=digest(payload), input_sha256=digest(input_payload))))
    return len(identity["tokens"]), calls


def navhard_metric_groups(final, mapping, metrics):
    table = final.set_index("token")
    def weighted(keys):
        rows = table.loc[keys]
        return np.average(rows[list(metrics)].to_numpy(dtype=float), axis=0, weights=rows.weight)
    records = {}
    for (first, second), children in mapping.items():
        s1 = weighted([first]) * weighted([x[0] for x in children])
        s2 = weighted([second]) * weighted([x[1] for x in children])
        records[first] = (s1 + s2) / 2
    return pd.DataFrame.from_dict(records, orient="index", columns=metrics).sort_index()


def confint(values, sessions, weights):
    matrix = values.to_numpy(dtype=float)
    mass = weights.to_numpy(dtype=float)
    keep = np.isfinite(matrix).all(axis=1) & np.isfinite(mass) & (mass > 0)
    if not keep.any():
        return {"scenes": 0, "acquisition_sessions": 0, "intervals_0_1": {}}
    data = matrix[keep]
    weights = mass[keep]
    codes, categories = pd.factorize(sessions[keep])
    blocks = len(categories)
    totals = np.zeros((blocks, data.shape[1]))
    np.add.at(totals, codes, data * weights[:, None])
    denominator = np.bincount(codes, weights=weights)
    draws = np.random.default_rng(20261202).multinomial(blocks, np.full(blocks, 1/blocks), size=4000)
    lo, hi = np.quantile(draws @ totals / (draws @ denominator)[:, None], (0.025, 0.975), axis=0)
    central = np.average(data, axis=0, weights=weights)
    intervals = {k: {"mean": float(m), "lo": float(l), "hi": float(h)}
                 for k, m, l, h in zip(values, central, lo, hi, strict=True)}
    return {"scenes": int(keep.sum()), "acquisition_sessions": blocks, "intervals_0_1": intervals}


def panel_metrics(tables, logs, weights, mask=None):
    summary = {}
    for key in OUTCOMES:
        if key not in tables["bb"].columns:
            continue
        arm = pd.DataFrame({name: table[key] for name, table in tables.items()})
        for x, y in CONTRASTS:
            arm[f"{x}_minus_{y}"] = arm[x] - arm[y]
        use = arm.index if mask is None else arm.index[mask]
        summary[key] = confint(arm.loc[use], logs.loc[use], weights.loc[use])
    return summary


def aggregate(groups, output, run_hash, version, split, seed):
    mapping = None
    if version == 1:
        metrics = projection.v1.METRICS[1:]
    else:
        from aggregate import V2_FIELDS, reduce_seed
        metrics = V2_FIELDS
        if split == "NAVHARD":
            mapping = {(a, b): [tuple(pair) for pair in matches] for a, b, matches in read_json(projection.v2.MAPPING).values()}
            exact = {token for (a, b), pairs in mapping.items() for token in (a,b,*[t for pair in pairs for t in pair])}
            if len(mapping) != 225 or exact != metadata.keys():
                raise ValueError("NAVHARD must preserve complete official groups")
    raw, inputs = [], []
    for group in groups:
        path, in_path, mark_path = projection.paths(output, group)
        scores, observations, mark = file_bytes(path), file_bytes(in_path), read_json(mark_path)
        if (mark["identity"]["run_hash"] != run_hash or digest(scores) != mark["score_sha256"] or
                digest(observations) != mark["input_sha256"]):
            raise ValueError(f"Yield checkpoint invalid at {mark_path}")
        raw.extend(pickle.loads(gzip.decompress(scores)))
        inputs.extend(json.loads(line) for line in gzip.decompress(observations).splitlines())
    panel = pd.DataFrame(inputs).set_index("token").sort_index()
    frame = pd.DataFrame(raw)
    if len(frame) != len(metadata) * len(ARMS) or frame.duplicated(["arm", "token"]).any() or not panel.index.is_unique:
        raise ValueError("Yield scoring is not a complete paired panel")
    tables, details, parity = {}, {}, {}
    actual = [key for key in OUTCOMES if key == "score" or key in metrics]
    for arm, data in frame.groupby("arm", sort=False):
        if version == 2:
            final, details[arm] = reduce_seed(data.copy(), version, mapping)
        else:
            final = data
            details[arm] = {"value": float(final.score.mean() * 100)}
        if arm in ("aa", "bb"):
            parity[arm] = projection.parity(final, version, split, "il" if arm == "aa" else "rl", seed, metrics)
        elif arm == "anchored" and split in ("TEST", "NAVHARD"):
            source = ROOT / f"results/projection/clock-v{version}-{split.lower()}/anchored.csv.gz"
            archived = pd.read_csv(source, dtype={"token": str}).set_index("token").score
            observed = final.set_index("token").score
            difference = np.max(np.abs(observed - archived))
            if not np.isfinite(difference) or difference > 1e-10:
                raise ValueError(f"Existing anchored scores changed: {difference}")
            parity[arm] = float(difference)
        keep = ["token", "score", *metrics]
        if version == 2:
            keep.extend(["log_name", "start_time", "pdm_score"])
        if mapping:
            keep.append("weight")
        view = final[keep].set_index("token").sort_index()
        if not view.index.equals(panel.index):
            raise ValueError(f"Yield case identity differs in {arm}")
        csv = view.to_csv().encode()
        projection.v1.atomic_bytes(output / f"{arm}.csv.gz", gzip.compress(csv, compresslevel=3, mtime=0))
        tables[arm] = view
    sessions = panel.log_id.str.replace(r"_\d+_\d+$", "", regex=True)
    weights = tables["bb"].weight if mapping else pd.Series(1., index=panel.index)
    flags = panel.text_gate
    text_rows = panel_metrics(tables, sessions, weights, flags)
    if mapping:
        groups_arms = {name: navhard_metric_groups(table.reset_index(), mapping, actual) for name, table in tables.items()}
        for arm, result in groups_arms.items():
            if not np.isclose(result.score.mean() * 100, details[arm]["value"], atol=1e-10, rtol=0):
                raise ValueError(f"NAVHARD group score disagrees with official aggregate for {arm}")
        group_ids = groups_arms["bb"].index
        group_sessions = sessions.loc[group_ids]
        group_weights = pd.Series(1., index=group_ids)
        group_flag = pd.Series({a: bool(flags.loc[[a,b,*[t for pair in pairs for t in pair]]].any())
                                for (a,b), pairs in mapping.items()}).loc[group_ids]
        overall = panel_metrics(groups_arms, group_sessions, group_weights)
        subgroups = {"groups_with_text": int(group_flag.sum()), "official_results": panel_metrics(groups_arms, group_sessions, group_weights, group_flag)}
    else:
        overall = panel_metrics(tables, sessions, weights)
        subgroups = None
    nc = "no_at_fault_collisions"
    counts = {}
    for name in ARMS:
        old, new = tables["anchored"][nc], tables[name][nc]
        worse, better = new < old, new > old
        one_to_zero, zero_to_one = (old == 1) & (new == 0), (old == 0) & (new == 1)
        counts[name] = {"all": {"worse": int(worse.sum()), "better": int(better.sum()), "one_to_zero": int(one_to_zero.sum()),
                                "zero_to_one": int(zero_to_one.sum())},
                        "text": {"worse": int((worse & flags).sum()), "better": int((better & flags).sum()),
                                 "one_to_zero": int((one_to_zero & flags).sum()), "zero_to_one": int((zero_to_one & flags).sum())}}
    reductions = np.asarray(list(panel.reductions_m))
    summary = {"all": int(len(panel)), "verbal": int(flags.sum()), "kinematic": int(panel.kinematic_gate.sum()),
               "shuffle": int(panel.shuffled_text.sum()), "effective_cap_all": int(panel.cap_changes_schedule.sum()),
               "effective_cap_text": int((panel.cap_changes_schedule & flags).sum()), "max_cut_m": float(reductions.max()),
               "per_knot_mean_cut_all_m": reductions.mean(axis=0).tolist(),
               "per_knot_mean_cut_text_m": reductions[flags.to_numpy()].mean(axis=0).tolist() if flags.any() else None}
    examples = {}
    for match in PREFIXES:
        texts = panel[panel.affirmed_prefix == match]
        if len(texts):
            examples[match] = [{"token": t, "reasoning": text} for t, text in texts.reasoning.iloc[:4].items()]
    return {"official_by_arm": details, "max_baseline_delta": parity, "overall_clustered": overall,
            "text_scene_diagnostics": text_rows, "navhard_text_group_diagnostics": subgroups,
            "gate_counts": summary, "collision_changes": counts, "prefix_counts": dict(Counter(panel.affirmed_prefix.dropna())),
            "explicit_action_strings": examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, type=int, choices=(1,2))
    parser.add_argument("--split", required=True, choices=projection.v2.COUNTS)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=20261122)
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if (not output.is_relative_to(ROOT / "results/yield-clock") or not 1 <= args.workers <= len(os.sched_getaffinity(0)) or
            (args.smoke and args.split != "TUNE") or (args.split == "NAVHARD" and args.version != 2)):
        parser.error("Provide project-local output, assigned CPU workers, and a supported NAVSIM split")
    start = monotonic()
    for name in ("raw", "inputs", "cache"):
        (output / name).mkdir(exist_ok=True, parents=True)
    cache = output / "cache"
    os.environ.update(XDG_CACHE_HOME=str(cache), NUMBA_CACHE_DIR=str(cache / "numba"),
                      MPLCONFIGDIR=str(cache / "matplotlib"), TMPDIR=str(cache))
    selected = read_json(BINDING)[args.split]
    if len(selected) != projection.v2.COUNTS[args.split]:
        raise ValueError("Official scoring panel coverage changed")
    if args.smoke:
        wanted = projection.v2.smoke_selection(args.split)
        selected = [r for r in selected if r["token"] in wanted]
    groups = projection.prediction_groups(args.split, selected)
    queries = read_json(projection.QUERIES)
    projection.query_rows = {row["query"]: queries[row["query"]] for row in selected}
    global metadata, shuffled
    metadata = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for partial in pool.map(prepare, ((group, args.seed) for group in groups)):
            if metadata.keys() & partial.keys():
                raise ValueError("Duplicate yield metadata")
            metadata.update(partial)
    if len(metadata) != len(selected):
        raise ValueError("Yield metadata coverage is incomplete")
    shuffled, speed_bins = flags_by_speed(metadata, args.split)
    files = (Path(__file__), Path(__file__).with_name("policy.py"), ROOT / "src/projection/clock_policy.py",
             ROOT / "src/projection/score_main.py", ROOT / "src/operators.py", BINDING, projection.QUERIES,
             ROOT / "notes/yield-clock.md", ROOT / "logs/yield-language-tune-sample.log")
    protocol = {"version": args.version, "split": args.split, "seed": args.seed, "scope": "exploratory" if args.split == "TEST" else "independent scoring panel",
                "arms": ARMS, "prefixes": PREFIXES, "speed_bin_edges": SPEED_BIN_EDGES, "shuffle_salt": SHUFFLE_SALT,
                "sources": {str(p): digest(file_bytes(p)) for p in files}, "speed_bin_counts": speed_bins,
                "binding": {group["id"]: group["qwen_sha256"] for group in groups},
                "panel_sha256": digest(projection.v1.encode(sorted(metadata)))}
    payload = projection.v1.encode(protocol)
    run_hash = digest(payload)
    print(f"Prepared {len(metadata)} {args.split} scenarios in {monotonic()-start:.1f}s", flush=True)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = output / "protocol.json"
        if result.exists() and file_bytes(result) != payload:
            raise ValueError("Result directory has a different scoring contract")
        if not result.exists():
            projection.v1.atomic_bytes(result, payload)
        if args.version == 1:
            projection.v1.init_worker(cache)
        else:
            projection.v2.initialize(args.split, cache)
        projection.shard = score_group
        calls = projection.score_all(groups, output, run_hash, args.version, args.split, args.seed, args.workers)
        report = aggregate(groups, output, run_hash, args.version, args.split, args.seed)
        report.update(status="accepted", scenes=len(metadata), singleton_calls=calls, protocol_sha256=run_hash,
                      score_version=args.version, scope=protocol["scope"], seconds=monotonic()-start)
        projection.v1.atomic_bytes(output / "acceptance.json", projection.v1.encode(report))
        print(f"Accepted {report['scenes']} scenarios; {report['gate_counts']}; baseline {report['max_baseline_delta']}", flush=True)


if __name__ == "__main__":
    main()
