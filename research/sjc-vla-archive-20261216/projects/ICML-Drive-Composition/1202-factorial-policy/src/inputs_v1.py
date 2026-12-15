"""Read paired NAVSIM scene trajectories from accepted upstream baselines."""

import errno
import gzip
import hashlib
import json
from pathlib import Path
from time import sleep

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[3]
QWEN_BASE = WORKSPACE / "Qwen-Drive/1126-batch1-baseline"
QWEN_RUN = QWEN_BASE / "work/sdk20-rerun"
BINDING = QWEN_BASE / "resources/nav-scoring.json"
ALPA_BASE = WORKSPACE / "Alpamayo/1121-first-baselines"
ALPA_RUN = ALPA_BASE / "work/navsim/formal"
SPLIT_COUNTS = {"TRAIN": 85813, "TUNE": 17475, "TEST": 12146}
SEEDS = (20261121, 20261122, 20261123)
MODELS = ("il", "rl", "1.5", "edge-single")
ALPA_MODELS = {"1.5", "edge-single"}
RETRYABLE = {errno.ESTALE, errno.EIO, errno.EAGAIN, errno.ETIMEDOUT}


def retry(operation):
    for attempt in range(6):
        try:
            return operation()
        except OSError as error:
            if error.errno not in RETRYABLE or attempt == 5:
                raise
            sleep(0.1 * 2**attempt)


def file_bytes(path):
    return retry(Path(path).read_bytes)


def read_json(path):
    return json.loads(file_bytes(path))


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def selected_rows(split, tokens=None, limit=None, offset=0):
    source = file_bytes(BINDING)
    entries = json.loads(source)[split]
    by_token = {row["token"]: row for row in entries}
    if len(entries) != SPLIT_COUNTS[split] or len(by_token) != len(entries):
        raise ValueError(f"Unexpected NAVSIM v1.1 {split} binding coverage")
    if tokens is None:
        wanted = sorted(by_token)
    else:
        if len(set(tokens)) != len(tokens) or not set(tokens) <= by_token.keys():
            raise ValueError(f"Token list contains duplicates or tokens outside {split}")
        wanted = tokens
    wanted = wanted[offset:] if limit is None else wanted[offset:offset + limit]
    if not wanted:
        raise ValueError("The selection contains no scenes")
    return [by_token[token] for token in wanted], digest(source)


def source_partition(split):
    return "v1-test" if split == "TEST" else "v1-train"


def alpa_index(model, split, selected):
    paths = {}
    for root in sorted(ALPA_RUN.glob(f"alpa1121-navsim-{model}-{split.lower()}-*-v1")):
        plan_path = root / "plan.json"
        raw = file_bytes(plan_path)
        plan = json.loads(raw)
        accepted = read_json(root / "ACCEPTED.json")
        if (plan["model"], plan["split"], plan["seeds"]) != (model, split, list(SEEDS)):
            raise ValueError(f"Unexpected Alpamayo split/seed binding in {plan_path}")
        if (accepted["status"], accepted["plan_sha256"], accepted["scenes"]) != (
            "accepted", digest(raw), len(plan["cases"])
        ) or 1 not in accepted["versions"]:
            raise ValueError(f"Unaccepted Alpamayo shard {root}")
        ranks = plan["ranks"]
        for pos, case in enumerate(plan["cases"]):
            token = case["token"]
            if token not in selected:
                continue
            row = selected[token]
            if token in paths or (row["log_name"], row["cache_v1"]) != (case["log_name"], case["metric_cache"]):
                raise ValueError(f"Inconsistent Alpamayo mapping for {token}")
            paths[token] = root / f"rank-{pos % ranks:02d}/predictions/{pos // ranks:06d}.json"
        if paths.keys() == selected.keys():
            return paths
    if missing := selected.keys() - paths.keys():
        raise ValueError(f"Missing {len(missing)} accepted {model} trajectories in {split}")
    return paths


def source_groups(split, rows, models, group_size):
    """Locate selected scenes by committed Qwen shard or Alpamayo rank plan."""
    selected = {row["token"]: row for row in rows}
    alpa_paths = {model: alpa_index(model, split, selected) for model in models if model in ALPA_MODELS}
    if len(alpa_paths) == len(models):
        for index in range(0, len(rows), group_size):
            yield make_group(f"{index // group_size:05d}", rows[index:index + group_size], alpa_paths)
        return

    by_query = {row["query"]: row for row in rows}
    base = QWEN_RUN / "nav-inference" / source_partition(split)
    seen = set()
    for receipt in sorted(base.glob("[0-9]*/COMPLETE.json")):
        record = read_json(receipt)
        if record["predictions"] != len(record["queries"]) * 2 * len(SEEDS):
            raise ValueError(f"Incomplete Qwen checkpoint {receipt}")
        queries = by_query.keys() & set(record["queries"])
        if queries & seen:
            raise ValueError(f"Duplicate Qwen query assignments in {receipt}")
        if not queries:
            continue
        seen.update(queries)
        group = sorted((by_query[query] for query in queries), key=lambda row: row["token"])
        yield make_group(receipt.parent.name, group, alpa_paths,
                         receipt.parent / "predictions.jsonl.gz", record["sha256"]["predictions.jsonl.gz"])
    if missing := by_query.keys() - seen:
        raise ValueError(f"Missing {len(missing)} accepted Qwen trajectories in {split}")


def make_group(group_id, rows, alpa_paths, qwen_path=None, qwen_sha256=None):
    targets = {model: {row["token"]: index[row["token"]] for row in rows}
               for model, index in alpa_paths.items()}
    return dict(id=group_id, rows=rows, alpamayo=targets, qwen_path=qwen_path, qwen_sha256=qwen_sha256)


def finite_plan(poses, size=8):
    plan = np.asarray(poses, dtype=np.float64)
    if plan.shape != (size, 3) or not np.isfinite(plan).all():
        raise ValueError(f"Expected {size} finite XY-yaw poses, received {plan.shape}")
    return plan


def qwen_rows(group, models, seed):
    path = group["qwen_path"]
    if path is None:
        return {}
    payload = file_bytes(path)
    if digest(payload) != group["qwen_sha256"]:
        raise ValueError(f"Qwen trajectory checkpoint hash mismatch in {path}")
    selected = {row["query"]: row for row in group["rows"]}
    qwen_models = set(models) - ALPA_MODELS
    results = {}
    for line in gzip.decompress(payload).splitlines():
        row = json.loads(line)
        query, model = row["query"], row["model"]
        if query not in selected or model not in qwen_models or row["seed"] != seed:
            continue
        scene = selected[query]
        key = scene["token"], model
        if key in results or (row["token"], row["log_name"], row["action_seed"]) != (scene["token"], scene["log_name"], seed):
            raise ValueError(f"Inconsistent Qwen checkpoint identity for {path} {key}")
        plan = finite_plan(row["submitted_trajectory"])
        native = finite_plan(row["native_trajectory"], size=50)
        if (row["source_hz"], row["submitted_hz"]) != (10, 2) or not np.array_equal(plan, native[4:40:5]):
            raise ValueError(f"Inconsistent Qwen 10 Hz to 2 Hz projection for {key}")
        results[key] = plan, native[44:50:5], {"path": str(path), "sha256": group["qwen_sha256"], "sample_id": row["sample_id"],
                              "processed_input_sha256": row["processed_input_sha256"],
                              "expert_noise_sha256": row["expert_noise_sha256"]}
    if len(results) != len(selected) * len(qwen_models):
        raise ValueError(f"Missing paired Qwen predictions in {path}")
    return results


def alpa_row(path, model, token, seed):
    raw = file_bytes(path)
    record = json.loads(raw)
    if (record["model"], record["token"], record["seeds"], record["candidate_count"]) != (model, token, list(SEEDS), 1):
        raise ValueError(f"Inconsistent Alpamayo checkpoint identity for {path}")
    index = SEEDS.index(seed)
    return finite_plan(record["plans"][index]), None, {"path": str(path), "sha256": digest(raw),
                                                "forced_action_token": record["forced_action_token"][index]}


def paired(group, models, seed):
    qwen = qwen_rows(group, models, seed)
    for row in group["rows"]:
        token = row["token"]
        plans_and_sources = [alpa_row(group["alpamayo"][model][token], model, token, seed)
                             if model in ALPA_MODELS else qwen[token, model] for model in models]
        (a, extra_a, source_a), (b, extra_b, source_b) = plans_and_sources
        yield row, a, b, extra_a, extra_b, {"a": dict(source_a, model=models[0]), "b": dict(source_b, model=models[1])}
