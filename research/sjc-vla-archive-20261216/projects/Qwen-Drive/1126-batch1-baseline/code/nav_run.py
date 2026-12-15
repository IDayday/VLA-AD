"""Plan, resume and score the staged NAVSIM queries."""

import argparse
from collections import Counter
import gzip
import os
import json
from pathlib import Path
import pickle
import sys

from batch_contract import (
    BASELINE, COUNTS, HEADS, MAIN_SEED, RESOURCES, SEEDS, VLM, atomic, encode, exclusive, read, sha256, write,
)

MODE = "reasoning_planning"


def shard_keys(queries, size):
    # Keep queries from the same log together, allowing reuse of parsed history.
    ids = sorted(queries, key=lambda key: (queries[key]["raw_path"], queries[key]["frame_index"] or 0, key))
    return [ids[i:i + size] for i in range(0, len(ids), size)]


def read_lines(path):
    with gzip.open(path, "rt") as handle:
        yield from map(json.loads, handle)


def infer(args):
    import torch
    from safetensors.torch import save_file
    from audit import RecordedPolicy, cache_identity
    from nav_input import load_scene

    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Bind one PPU to each worker")
    queries = read(args.queries)
    shards = shard_keys(queries, args.chunk)
    with exclusive(args.output / f"rank-{args.rank:02}.lock"):
        binding = {"queries_sha256": sha256(args.queries), "seeds": list(SEEDS), "chunk": args.chunk,
                   "mode": MODE, "vlm": VLM}
        lock = args.output / "binding.lock"
        with exclusive(lock, wait=True):
            path = args.output / "binding.json"
            if path.exists() and read(path) != binding:
                raise ValueError("Cannot resume outputs with different inputs or settings")
            write(path, binding)
        policy = None
        for shard in range(args.rank, len(shards), args.ranks):
            root = args.output / f"{shard:05}"
            receipt = root / "COMPLETE.json"
            keys = shards[shard]
            if receipt.exists():
                finished = read(receipt)
                if finished["queries"] != keys or any(
                        sha256(root / name) != digest for name, digest in finished["sha256"].items()):
                    raise ValueError(f"Unusable shard receipt: {root}")
                continue
            if policy is None:
                policy = RecordedPolicy("il", both=True)
            captured = {}
            count = 0
            predictions = root / "predictions.jsonl.gz"
            with atomic(predictions) as temp, gzip.open(temp, "wb", compresslevel=3) as stream:
                for key in keys:
                    case = queries[key]
                    take = bool({"TRAIN", "TUNE"} & set(case["splits"]))
                    scene, index = load_scene(case)
                    results, vectors = policy.recorded(scene, SEEDS, locations=((-1, "last"),) if take else ())
                    representation = None
                    if take:
                        loc, = vectors
                        turn = results["il", MAIN_SEED][1]
                        representation = cache_identity(turn, VLM)
                        tensors = vectors[loc]
                        dimensions = {"h_post_block": (2560,), "a_down_proj": (9216,)}
                        for name, tensor in tensors.items():
                            if tuple(tensor.shape) != dimensions[name] or tensor.dtype != torch.bfloat16:
                                raise ValueError(f"Unexpected VLM representation: {name} {tensor.dtype} {tensor.shape}")
                        previous = captured.setdefault(representation, {n: t.cpu().contiguous() for n, t in tensors.items()})
                        if any(not torch.equal(previous[n], t.cpu()) for n, t in tensors.items()):
                            raise RuntimeError("Identical cache identity produced different representations")
                    for (head, seed), (plan, turn) in results.items():
                        keep = representation if seed == MAIN_SEED else None
                        row = {"sample_id": f"navsim/{key}/{head}/{seed}", "query": key, "token": scene.token,
                               "log_name": case["log_name"], "scene": index["scene"], "splits": case["splits"],
                               "model": head, "seed": seed, "decision_step": 0,
                               "timestamp_us": index["camera_timestamps_us"][-1], "input": index,
                               "native_trajectory": plan.tolist(), "submitted_trajectory": plan[4:40:5].tolist(),
                               "source_hz": 10, "submitted_hz": 2, "representation": keep, **turn}
                        stream.write(encode(row) + b"\n")
                        count += 1
            paths = [predictions]
            if captured:
                target = root / "representations.safetensors"
                ordered = sorted(captured)
                dimensions = ("h_post_block", "a_down_proj")
                with atomic(target) as temp:
                    save_file({name: torch.stack([captured[key][name] for key in ordered]) for name in dimensions},
                              str(temp), metadata={"vlm_sha256": VLM, "layer": "-1", "token": "last_cache_token"})
                write(root / "representation-index.json", {key: i for i, key in enumerate(ordered)})
                paths += [target, root / "representation-index.json"]
            write(receipt, {"queries": keys, "predictions": count, "representations": len(captured),
                            "sha256": {path.name: sha256(path) for path in paths}})
            print(f"rank={args.rank} shard={shard} queries={len(keys)} predictions={count}", flush=True)


def scoring_runtime(version):
    helper = BASELINE / "code" / ("navsim_r2" if version == 2 else "navsim")
    sys.path.insert(0, str(helper))
    from score import runtime, score_case, scoring
    runtime(version)
    return score_case, scoring


def score(args):
    import numpy as np

    bindings = read(args.scoring)
    members = {row["query"]: row for row in bindings[args.split]}
    score_case, scoring = scoring_runtime(args.version)
    os.environ["NAVSIM_EXP_ROOT"] = str(args.output.resolve())
    settings = scoring(args.version, navhard=args.split == "NAVHARD")
    if args.version == 1 and np.__version__.startswith("1."):
        # Some v1 training caches were serialized under NumPy 2. Load
        # NumPy-dependent evaluator extensions before exposing these aliases.
        sys.modules.setdefault("numpy._core.numeric", np.core.numeric)
        sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
    paths = sorted(args.predictions.glob("[0-9]*/COMPLETE.json"))
    queries = read(args.queries)
    if not members.keys() <= {key for key, row in queries.items() if args.split in row["splits"]}:
        raise ValueError("Score bindings do not match the inference cohort")
    covered = set()
    for i, receipt in enumerate(paths):
        root = receipt.parent
        keys = set(read(receipt)["queries"]) & members.keys()
        if not keys:
            continue
        if covered & keys:
            raise ValueError("Duplicate prediction shards")
        covered.update(keys)
        if i % args.ranks != args.rank:
            continue
        target = args.output / f"{root.name}.pkl"
        checkpoint = target.with_suffix(".json")
        source = root / "predictions.jsonl.gz"
        identity = {"prediction_sha256": read(receipt)["sha256"][source.name],
                    "binding_sha256": sha256(args.scoring), "version": args.version, "split": args.split}
        with exclusive(target.with_suffix(".lock")):
            if checkpoint.exists():
                saved = read(checkpoint)
                if saved != {**identity, "output_sha256": sha256(target)}:
                    raise ValueError(f"Invalid scoring checkpoint {target}")
                continue
            if sha256(source) != identity["prediction_sha256"]:
                raise ValueError(f"Prediction shard changed after completion: {source}")
            scores = []
            seen = set()
            for row in read_lines(source):
                if row["query"] not in keys:
                    continue
                entry = members[row["query"]]
                ids = row["query"], row["model"], row["seed"]
                if ids in seen or row["token"] != entry["token"]:
                    raise ValueError(f"Duplicated or mismatched prediction {ids}")
                seen.add(ids)
                plan = np.asarray(row["native_trajectory"])
                submitted = np.asarray(row["submitted_trajectory"])
                if plan.shape != (50, 3) or not np.isfinite(plan).all() or not np.array_equal(submitted, plan[4:40:5]):
                    raise ValueError(f"Bad submitted trajectory {ids}")
                case = dict(entry, metric_cache=entry["cache_v1"], navhard=args.split == "NAVHARD")
                scores.extend(score_case(args.version, case, {"token": row["token"], "candidate_count": 1,
                    "model": row["model"], "seeds": [row["seed"]], "plans": [submitted]}, settings))
            if seen != {(query, head, seed) for query in keys for head in HEADS for seed in SEEDS}:
                raise ValueError(f"Incomplete inference shard {root}")
            with atomic(target) as tmp:
                tmp.write_bytes(pickle.dumps(scores, protocol=pickle.HIGHEST_PROTOCOL))
            write(checkpoint, {**identity, "output_sha256": sha256(target)})
            print(args.version, args.split, root.name, len(scores), flush=True)
    if covered != members.keys():
        raise ValueError(f"Missing {len(members.keys() - covered)} prediction queries for {args.split}")


def combine(args):
    import numpy as np
    import pandas as pd

    scoring_runtime(args.version)
    from aggregate import reduce_seed
    members = read(args.scoring)[args.split]
    tokens = {row["token"] for row in members}
    mapping = None
    if args.split == "NAVHARD":
        groups = read(RESOURCES / "navhard-mapping.json")
        mapping = {}
        for a, b, pairs in groups.values():
            group = {a, b, *(token for pair in pairs for token in pair)}
            if group & tokens:
                if group - tokens:
                    raise ValueError(f"Incomplete NAVHARD group {a}")
                mapping[a, b] = [tuple(pair) for pair in pairs]
    records = []
    for path in sorted(args.scores.glob("*.pkl")):
        check = read(path.with_suffix(".json"))
        if (check["output_sha256"] != sha256(path) or check["split"] != args.split
                or check["version"] != args.version or check["binding_sha256"] != sha256(args.scoring)):
            raise ValueError(f"Score identity or digest mismatch: {path}")
        records.extend(pickle.loads(path.read_bytes()))
    raw = pd.DataFrame(records)
    expected = {(token, head, seed) for token in tokens for head in HEADS for seed in SEEDS}
    found = set(raw[["token", "model", "seed"]].itertuples(index=False, name=None))
    if found != expected or len(found) != len(raw):
        raise ValueError("Expected exactly one score per scene, model and seed")
    summaries = []
    for (head, seed), cohort in raw.groupby(["model", "seed"]):
        final, summary = reduce_seed(cohort.copy(), args.version, mapping)
        target = args.output / f"{head}-{seed}.csv.gz"
        with atomic(target) as temp:
            final.drop(columns=["ego_simulated_states", "weighted_metrics", "weighted_metrics_array",
                                "weighted_metrics_weights"], errors="ignore").to_csv(
                                    temp, compression="gzip", index=False)
        summaries.append({"model": head, "seed": int(seed), "scenes": len(tokens), **summary})
    by_head = {}
    for head in HEADS:
        values = [row["value"] for row in summaries if row["model"] == head]
        by_head[head] = {"mean": float(np.mean(values)), "seed_std": float(np.std(values)),
                         "main_seed_value": next(row["value"] for row in summaries
                             if row["model"] == head and row["seed"] == MAIN_SEED)}
    write(args.output / "summary.json", {"version": args.version, "split": args.split,
          "scenes": len(tokens), "full": len(tokens) == COUNTS[args.split], "main_seed": MAIN_SEED,
          "groups": len(mapping) if mapping is not None else None, "rows": summaries, "models": by_head})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("infer", "score", "combine"):
        cmd = commands.add_parser(name)
        cmd.add_argument("output", type=Path)
        if name in ("infer", "score"):
            cmd.add_argument("--queries", type=Path, default=RESOURCES / "nav-queries.json")
            cmd.add_argument("--ranks", type=int, default=1)
            cmd.add_argument("--rank", type=int, default=0)
        if name == "infer":
            cmd.add_argument("--chunk", type=int, default=96)
        else:
            cmd.add_argument("--scoring", type=Path, default=RESOURCES / "nav-scoring.json")
            cmd.add_argument("--version", type=int, choices=(1, 2), required=True)
            cmd.add_argument("--split", choices=COUNTS, required=True)
            cmd.add_argument("--predictions" if name == "score" else "--scores", type=Path, required=True)
    args = parser.parse_args()
    if args.command != "combine" and not 0 <= args.rank < args.ranks:
        parser.error("Rank outside the assigned worker count")
    if args.command != "infer" and (args.split, args.version) == ("NAVHARD", 1):
        parser.error("NAVHARD requires v2")
    {"infer": infer, "score": score, "combine": combine}[args.command](args)


if __name__ == "__main__":
    main()
