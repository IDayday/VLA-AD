"""Export score-free Qwen-Drive candidates and separately align frozen NAVSIM v1.1 scores."""

import argparse
from contextlib import contextmanager
import csv
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np


PILOT = Path(__file__).resolve().parents[1]
BASELINE = Path("/mnt/workspace/Qwen-Drive/1126-batch1-baseline")
OUTPUT = PILOT / "inputs/candidate-bank"
PHASES = {"TRAIN": "v1-train", "TUNE": "v1-train", "TEST": "v1-test"}
EXPECTED = {"TRAIN": 85813, "TUNE": 17475, "TEST": 12146}
HEADS = ("il", "rl")
SEEDS = (20261121, 20261122, 20261123)
AXES = {"heads": np.asarray(HEADS, dtype="S2"), "seeds": np.asarray(SEEDS, dtype=np.int32)}
SLOTS = {(head, seed): (h, s) for h, head in enumerate(HEADS) for s, seed in enumerate(SEEDS)}
SAMPLE_SHAPE = (len(HEADS), len(SEEDS))
METRICS = (
    "score", "no_at_fault_collisions", "drivable_area_compliance", "ego_progress",
    "time_to_collision_within_bound", "comfort", "driving_direction_compliance",
)
SCHEMA_VERSION = 1


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


@contextmanager
def atomic(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    with atomic(path) as temporary:
        temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def write_npz(path, **arrays):
    with atomic(path) as temporary, temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    return sha256(path)


def fingerprint(path):
    return {"path": str(path), "sha256": sha256(path)}


def matching_artifact(path, expected):
    manifest = path.with_suffix(".json")
    if not path.is_file() or not manifest.is_file():
        return None
    record = read_json(manifest)
    if all(record.get(key) == value for key, value in expected.items()) and record.get("sha256") == sha256(path):
        return record
    return None


def phase_sources(phase):
    run = BASELINE / "work/sdk20-rerun"
    root = run / "nav-inference" / phase
    binding_path = root / "binding.json"
    binding = read_json(binding_path)
    query_path = BASELINE / "resources/phases" / f"{phase}.json"
    query_identity = fingerprint(query_path)
    require(query_identity["sha256"] == binding["queries_sha256"], f"Query binding mismatch: {root}")
    require(tuple(binding["seeds"]) == SEEDS and binding["mode"] == "reasoning_planning", f"Unexpected binding: {root}")
    queries = read_json(query_path)
    keys = sorted(queries, key=lambda key: (queries[key]["raw_path"], queries[key]["frame_index"] or 0, key))
    chunk = binding["chunk"]
    shards = {f"{i // chunk:05}": keys[i:i + chunk] for i in range(0, len(keys), chunk)}
    actual = {path.parent.name for path in root.glob("[0-9]*/COMPLETE.json")}
    require(shards.keys() == actual,
            f"Receipt coverage mismatch in {phase}: missing={len(shards.keys() - actual)}, extra={len(actual - shards.keys())}")
    return root, queries, shards, {"binding": fingerprint(binding_path), "queries": query_identity}


def prediction_identity(root, shard, keys):
    receipt_path = root / shard / "COMPLETE.json"
    receipt = read_json(receipt_path)
    require(receipt["queries"] == keys and receipt["predictions"] == len(keys) * len(SLOTS),
            f"Unexpected shard receipt: {receipt_path}")
    prediction = root / shard / "predictions.jsonl.gz"
    return {
        "receipt": fingerprint(receipt_path),
        "predictions": {"path": str(prediction), "sha256": receipt["sha256"][prediction.name]},
    }


def candidate_slots(source, keys, queries):
    path = Path(source["predictions"]["path"])
    require(sha256(path) == source["predictions"]["sha256"], f"Prediction digest mismatch: {path}")
    index = {key: row for row, key in enumerate(keys)}
    lines = np.full((len(keys), *SAMPLE_SHAPE), -1, dtype=np.int32)
    trajectories = np.empty((len(keys), *SAMPLE_SHAPE, 8, 3), dtype=np.float32)
    input_hashes = {}
    noise_hashes = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line, raw in enumerate(stream):
            row = json.loads(raw)
            query, head, seed = row["query"], row["model"], row["seed"]
            position = index[query], *SLOTS[head, seed]
            case = queries[query]
            require(lines[position] == -1, f"Repeated candidate: {path}:{line}")
            require((row["token"], row["log_name"], row["splits"]) ==
                    (case["token"], case["log_name"], case["splits"]), f"Query metadata mismatch: {path}:{line}")
            require(row["sample_id"] == f"navsim/{query}/{head}/{seed}" and row["action_seed"] == seed,
                    f"Sample key mismatch: {path}:{line}")
            recorded_input = row["processed_input_sha256"]
            require(len(recorded_input) == 64 and input_hashes.setdefault(query, recorded_input) == recorded_input,
                    f"Input changed across model or seed: {path}:{line}")
            recorded_noise = row["expert_noise_sha256"]
            require(len(recorded_noise) == 64 and noise_hashes.setdefault((query, seed), recorded_noise) == recorded_noise,
                    f"Same-index seed changed noise across heads: {path}:{line}")
            native = row["native_trajectory"]
            submitted = row["submitted_trajectory"]
            require(row["source_hz"] == 10 and row["submitted_hz"] == 2 and len(native) == 50
                    and submitted == native[4:40:5], f"Submitted trajectory mismatch: {path}:{line}")
            values = np.asarray(submitted, dtype=np.float64)
            require(values.shape == (8, 3) and np.isfinite(values).all(), f"Invalid submitted poses: {path}:{line}")
            trajectories[position] = values
            require(np.array_equal(values, trajectories[position]), f"Precision loss storing {path}:{line}")
            lines[position] = line
    require((lines >= 0).all(), f"Missing candidate slots: {path}")
    return trajectories, lines, input_hashes


def subset_indices(keys, queries, split):
    return [i for i, key in enumerate(keys) if split in queries[key]["splits"]]


def fixed_strings(values, size):
    encoded = [value.encode("ascii") for value in values]
    require(all(len(value) <= size for value in encoded), f"String exceeds declared width {size}")
    return np.asarray(encoded, dtype=f"S{size}")


def extract(output, splits, selected_shards):
    for phase in dict.fromkeys(PHASES[split] for split in splits):
        requested = [split for split in splits if PHASES[split] == phase]
        root, queries, shards, binding = phase_sources(phase)
        shard_names = selected_shards or list(shards)
        require(set(shard_names) <= shards.keys(), f"Unknown shard for {phase}: {set(shard_names) - shards.keys()}")
        entries = {split: {} for split in requested}
        for n, shard in enumerate(shard_names, 1):
            keys = shards[shard]
            indices = {split: subset_indices(keys, queries, split) for split in requested}
            if not any(indices.values()):
                continue
            source = prediction_identity(root, shard, keys)
            payload = None
            for split, positions in indices.items():
                if not positions:
                    continue
                path = output / "candidates" / split / f"{shard}.npz"
                identity = {"schema_version": SCHEMA_VERSION, "split": split, "source": source, "scenes": len(positions)}
                record = matching_artifact(path, identity)
                if record is None:
                    if payload is None:
                        payload = candidate_slots(source, keys, queries)
                    trajectories, lines, input_hashes = payload
                    scene_keys = [keys[i] for i in positions]
                    digest = write_npz(
                        path, **AXES, token=fixed_strings([queries[key]["token"] for key in scene_keys], 16),
                        query=fixed_strings(scene_keys, 32),
                        log_name=fixed_strings([queries[key]["log_name"] for key in scene_keys], 80),
                        input_sha256=fixed_strings([input_hashes[key] for key in scene_keys], 64),
                        source_line=lines[positions], trajectory=trajectories[positions],
                    )
                    record = {**identity, "sha256": digest, "candidates": len(positions) * len(SLOTS)}
                    write_json(path.with_suffix(".json"), record)
                entries[split][shard] = {"scenes": record["scenes"], "sha256": record["sha256"]}
            if n == len(shard_names) or n % 100 == 0:
                print(f"{phase}: {n}/{len(shard_names)} source shards visited", flush=True)
        for split, artifacts in entries.items():
            if not artifacts:
                continue
            token_list = [case["token"] for case in queries.values() if split in case["splits"]]
            require(len(token_list) == len(set(token_list)) == EXPECTED[split], f"Unexpected frozen {split} query coverage")
            scenes = sum(entry["scenes"] for entry in artifacts.values())
            manifest = {
                "schema_version": SCHEMA_VERSION, "phase": phase, "split": split, **binding,
                "heads": HEADS, "seeds": SEEDS, "scenes": scenes, "expected_scenes": EXPECTED[split],
                "candidates": scenes * len(SLOTS), "shards": artifacts, "full": scenes == EXPECTED[split],
                "trajectory_axes": ["scene", "head", "seed", "time", "coordinate"],
                "coordinates": ["x_m", "y_m", "yaw_rad"],
                "time_s": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
                "source_line_base": 0,
            }
            name = "manifest.json" if manifest["full"] else "preview.json"
            write_json(output / "candidates" / split / name, manifest)
            print(f"{split}: {scenes} scenes, {manifest['candidates']} candidates, {len(artifacts)} shards", flush=True)


def chosen_shards(root, requested):
    if requested:
        return requested
    path = root / "manifest.json"
    require(path.is_file(), f"Full candidate manifest missing: {path}; specify --shards for a preview")
    return list(read_json(path)["shards"])


def frozen_scores(root, split):
    summary = root / "summary"
    summary_path = summary / "summary.json"
    summary_record = read_json(summary_path)
    require(summary_record["version"] == 1 and summary_record["split"] == split and summary_record["full"]
            and summary_record["scenes"] == EXPECTED[split], f"Invalid frozen summary: {summary_path}")
    score_keys = [(row["model"], row["seed"]) for row in summary_record["rows"]]
    require(len(score_keys) == len(SLOTS) and set(score_keys) == SLOTS.keys(),
            f"Unexpected score summary keys: {summary_path}")
    identities = {"summary": fingerprint(summary_path), "csv": {}}
    scores = {}
    canonical = None
    for (head, seed), position in SLOTS.items():
        path = summary / f"{head}-{seed}.csv.gz"
        identities["csv"][path.name] = fingerprint(path)
        seen = set()
        running_score = []
        with gzip.open(path, "rt", newline="", encoding="utf-8") as stream:
            rows = csv.DictReader(stream)
            require(set(rows.fieldnames or ()) == {*METRICS, "token", "seed", "model"},
                    f"Unexpected score schema: {path}")
            for row in rows:
                token = row["token"]
                require(token not in seen and row["model"] == head and int(row["seed"]) == seed,
                        f"Repeated or mismatched score key: {token}, {path}")
                seen.add(token)
                values = [float(row[metric]) for metric in METRICS]
                require(all(0.0 <= value <= 1.0 for value in values), f"Invalid scores: {token}, {path}")
                running_score.append(values[0])
                if canonical is None:
                    scores[token] = np.empty((*SAMPLE_SHAPE, len(METRICS)), dtype=np.float64)
                require(token in scores, f"Score token missing from first panel: {token}, {path}")
                scores[token][position] = values
        require(len(seen) == EXPECTED[split] and (canonical is None or canonical == seen),
                f"Unequal official score token coverage: {path}")
        official_row = next(row for row in summary_record["rows"] if (row["model"], row["seed"]) == (head, seed))
        require(official_row["scenes"] == len(seen)
                and abs(float(np.mean(running_score)) * 100 - official_row["value"]) < 1e-10,
                f"CSV score mean differs from summary: {path}")
        canonical = seen
    return scores, identities


def align_scores(output, splits, selected_shards):
    binding = fingerprint(BASELINE / "resources/nav-scoring.json")
    for split in splits:
        phase = PHASES[split]
        source = BASELINE / "work/sdk20-rerun/nav-score" / phase / f"v1-{split}"
        candidate_root = output / "candidates" / split
        names = [name for name in chosen_shards(candidate_root, selected_shards)
                 if (candidate_root / f"{name}.npz").is_file()]
        require(names, f"No selected candidate shards for {split}")
        scores, score_sources = frozen_scores(source, split)
        references = {}
        seen = set()
        for name in names:
            candidate = candidate_root / f"{name}.npz"
            candidate_record = read_json(candidate.with_suffix(".json"))
            require(candidate_record["split"] == split and candidate_record["sha256"] == sha256(candidate),
                    f"Candidate manifest mismatch: {candidate}")
            checkpoint = source / "scores" / f"{phase}-{name}.json"
            checkpoint_record = read_json(checkpoint)
            require(checkpoint_record["prediction_sha256"] == candidate_record["source"]["predictions"]["sha256"]
                    and checkpoint_record["binding_sha256"] == binding["sha256"]
                    and checkpoint_record["version"] == 1 and checkpoint_record["split"] == split,
                    f"Official score checkpoint is not tied to these candidate bytes: {checkpoint}")
            with np.load(candidate, allow_pickle=False) as arrays:
                tokens = arrays["token"]
                require(all(np.array_equal(arrays[key], value) for key, value in AXES.items()),
                        f"Unexpected candidate axes: {candidate}")
            decoded = tokens.astype(str).tolist()
            require(len(decoded) == candidate_record["scenes"] == len(set(decoded))
                    and seen.isdisjoint(decoded) and all(token in scores for token in decoded),
                    f"Duplicate or unmatched candidate score key: {candidate}")
            seen.update(decoded)
            target = output / "scores" / split / f"{name}.npz"
            identity = {"schema_version": SCHEMA_VERSION, "split": split, "candidate_sha256": candidate_record["sha256"],
                        "score_checkpoint": fingerprint(checkpoint), "score_sources": score_sources, "score_binding": binding,
                        "scenes": len(tokens)}
            values = np.stack([scores[token] for token in decoded])
            record = matching_artifact(target, identity)
            if record is None:
                digest = write_npz(target, **AXES, token=tokens,
                                   **{name: values[..., i] for i, name in enumerate(METRICS)})
                record = {**identity, "sha256": digest}
                write_json(target.with_suffix(".json"), record)
            with np.load(target, allow_pickle=False) as arrays:
                require(np.array_equal(tokens, arrays["token"]) and
                        all(np.array_equal(arrays[key], value) for key, value in AXES.items()) and
                        all(np.array_equal(arrays[metric], values[..., i]) for i, metric in enumerate(METRICS)),
                        f"Written scores differ from official CSV: {target}")
            references[name] = {"scenes": len(tokens), "sha256": record["sha256"]}
        full = seen == scores.keys()
        require(selected_shards or full, f"Official coverage mismatch for {split}: {len(scores.keys() - seen)} missing tokens")
        manifest = {
            "schema_version": SCHEMA_VERSION, "split": split, "full": full, "scenes": len(seen),
            "expected_scenes": len(scores), "scores": len(seen) * len(SLOTS), "shards": references,
            "score_sources": score_sources, "score_binding": binding, "metrics": METRICS,
            "candidate_ids": ["token", "head", "seed"],
        }
        name = "manifest.json" if full else "preview.json"
        write_json(output / "scores" / split / name, manifest)
        print(f"{split}: exact match to {manifest['scores']} official score rows in {len(references)} shards", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("extract", "align-scores"))
    parser.add_argument("--split", nargs="+", choices=PHASES, default=["TRAIN", "TUNE"])
    parser.add_argument("--shards", nargs="+", metavar="ID", help="Source shard IDs, e.g. 00000 00008. Default: all.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    require(len(set(args.split)) == len(args.split), "Specify each split once")
    if args.shards:
        require(len(set(args.shards)) == len(args.shards)
                and all(len(shard) == 5 and shard.isascii() and shard.isdigit() for shard in args.shards),
                "Shard IDs must be unique five-digit numbers")
    if args.command == "align-scores":
        require("TEST" not in args.split or args.split == ["TEST"], "Request TEST scores explicitly on their own")
    output = args.output.resolve()
    require(PILOT in output.parents, f"Output must be within {PILOT}")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        operation = extract if args.command == "extract" else align_scores
        operation(output, args.split, args.shards)


if __name__ == "__main__":
    main()
