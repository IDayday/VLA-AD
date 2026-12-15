"""Validate the exact delivered population and publish campaign indexes."""

import argparse
import gzip
from pathlib import Path
import statistics
import sys

from batch_contract import (
    ALPAMAYO, BASELINE, COUNTS, HEADS, MAIN_SEED, RESOURCES, SEEDS, VLM, atomic, encode, read, sha256, write,
)
from nav_run import read_lines


def nav_index(root, queries_path, output):
    from safetensors import safe_open

    queries = read(queries_path)
    seen = set()
    vector_index = {}
    vector_refs = 0
    noise_fallbacks = 0
    expected_representation_refs = 2 * sum(bool({"TRAIN", "TUNE"} & set(row["splits"]))
                                           for row in queries.values())
    with atomic(output / "samples.jsonl.gz") as temp, gzip.open(temp, "wb", compresslevel=3) as stream:
        for receipt in sorted(root.glob("[0-9]*/COMPLETE.json")):
            shard = receipt.parent
            complete = read(receipt)
            for name, digest in complete["sha256"].items():
                if sha256(shard / name) != digest:
                    raise ValueError(f"Inference shard digest mismatch: {shard/name}")
            ids = set(complete["queries"])
            if ids & seen or ids - queries.keys() or complete["predictions"] != len(ids) * len(HEADS) * len(SEEDS):
                raise ValueError(f"Invalid shard population {shard}")
            seen.update(ids)
            index = {}
            if complete["representations"]:
                index = read(shard / "representation-index.json")
                path = shard / "representations.safetensors"
                with safe_open(str(path), framework="pt", device="cpu") as handle:
                    if handle.metadata() != {"vlm_sha256": VLM, "layer": "-1", "token": "last_cache_token"}:
                        raise ValueError(f"Unexpected representation metadata in {path}")
                    for name, dim in (("h_post_block", 2560), ("a_down_proj", 9216)):
                        value = handle.get_slice(name)
                        if value.get_shape() != [len(index), dim] or value.get_dtype() != "BF16":
                            raise ValueError(f"{path} invalid BF16 representation {name}")
                if set(index.values()) != set(range(complete["representations"])):
                    raise ValueError(f"Nonunique representation rows in {path}")
                for key, offset in index.items():
                    vector_index.setdefault(key, {"file": str(path.relative_to(root)), "row": offset})
            row_ids = set()
            used = set()
            for line_number, row in enumerate(read_lines(shard / "predictions.jsonl.gz")):
                query, model, seed = (row[k] for k in ("query", "model", "seed"))
                key = query, model, seed
                cache_id = row["representation"]
                expect = seed == MAIN_SEED and bool({"TRAIN", "TUNE"} & set(queries[query]["splits"]))
                if (key in row_ids or query not in ids or expect != bool(cache_id) or
                        (cache_id and cache_id not in index) or row["cache_length"] != row["last_valid_token_index"] + 1):
                    raise ValueError(f"Invalid trace or representation link at {shard}:{line_number}")
                row_ids.add(key)
                if cache_id:
                    used.add(cache_id)
                    vector_refs += 1
                noise_fallbacks += "expert_noise" in row
                stream.write(encode({k: row[k] for k in ("sample_id", "query", "model", "seed", "splits",
                    "token", "scene", "timestamp_us", "representation")} |
                    {"file": str((shard / "predictions.jsonl.gz").relative_to(root)), "line": line_number}) + b"\n")
            if row_ids != {(query, head, seed) for query in ids for head in HEADS for seed in SEEDS} or used != index.keys():
                raise ValueError(f"Incomplete samples or representations in {shard}")
        if seen != queries.keys() or vector_refs != expected_representation_refs:
            raise ValueError("Inference population is incomplete")
    write(output / "representations.json", vector_index)
    write(output / "acceptance.json", {"predictions_root": str(root), "queries": len(seen),
          "predictions": len(seen) * len(HEADS) * len(SEEDS), "representation_refs": vector_refs,
          "representation_rows": len(vector_index), "action_noise_fallbacks": noise_fallbacks,
          "main_seed": MAIN_SEED, "seeds": SEEDS})


def describe_nav(root, smoke=False):
    results = {}
    for version in (1, 2):
        summaries = {}
        for split, count in COUNTS.items():
            if version == 1 and split == "NAVHARD":
                continue
            path = root / f"v{version}-{split}/summary/summary.json"
            row = read(path)
            if not smoke and (not row["full"] or row["scenes"] != count):
                raise ValueError(f"Invalid full evaluation denominator in {path}")
            summaries[split] = row
        train, tune = summaries["TRAIN"], summaries["TUNE"]
        total = train["scenes"] + tune["scenes"]
        combined = []
        for a, b in zip(train["rows"], tune["rows"], strict=True):
            if (a["model"], a["seed"]) != (b["model"], b["seed"]):
                raise ValueError("TRAIN and TUNE metrics are unpaired")
            counts = {name: a["metric_counts"][name] + b["metric_counts"][name]
                      for name in a["metric_counts"]}
            combined.append({"model": a["model"], "seed": a["seed"], "scenes": total,
                             "value": (a["value"] * train["scenes"] + b["value"] * tune["scenes"]) / total,
                             "metric_counts": counts,
                             "metric_values": {name: sum((item["metric_values"][name] or 0) *
                                 item["metric_counts"][name] for item in (a, b)) / n if n else None
                                 for name, n in counts.items()}})
        summaries["NAVTRAIN"] = {"scenes": total, "rows": combined}
        results[version] = summaries
    return results


def closed_population(root, stage, smoke):
    from dispatch import assignments

    ranks = read(root / "dispatch.json")["ranks"]
    field = "clip_id" if stage == "alpasim" else "scenario_id"
    expected = {(head, row["seed"], row[field]) for group in assignments(stage, ranks, smoke)
                for head, cases in group.items() for row in cases}
    seen = {}
    alpa_cfg = None
    for worker in sorted(root.glob("rank-*/*")):
        head = worker.name
        if head not in HEADS or not worker.is_dir():
            continue
        if stage == "hugsim":
            rows = read(worker / "eval/acceptance.json")["evidence"]
            for row in rows:
                key = head, row["case"]["seed"], row["case"][field]
                if key in seen or row["case"]["controller"] != "corrected_heading_v1":
                    raise ValueError(f"Mismatched HUGSIM receipt {key}")
                seen[key] = row
        else:
            for receipt in sorted(worker.glob("attempt-*/receipts/*.json")):
                row = read(receipt)
                if not row["success"] or not row.get("replay"):
                    continue
                key = head, row["seed"], row[field]
                if key in seen or row["model"] != f"qwen-{head}" or row["navigation"] != "recorded":
                    raise ValueError(f"Mismatched AlpaSim receipt {key}")
                seen[key] = row
                alpa_cfg = receipt.parents[1] / "eval-config.yaml"
    if seen.keys() != expected:
        raise ValueError(f"{stage} coverage missing {len(expected - seen.keys())}, extra {len(seen.keys() - expected)}")
    return seen, alpa_cfg


def means(rows, value_key):
    groups = {}
    for head in HEADS:
        values = [row[value_key] for row in rows if row["model"] == head and row[value_key] is not None]
        groups[head] = {"mean": statistics.mean(values) if values else None,
                        "seed_std": statistics.pstdev(values) if values else None,
                        "main_seed": next(row[value_key] for row in rows if row["model"] == head and
                                          row["seed"] == MAIN_SEED)}
    return groups


def finish_closed(root, stage, smoke, output):
    seen, config = closed_population(root, stage, smoke)
    if stage == "alpasim":
        sys.path[:0] = [str(ALPAMAYO / "config/nurec-ppu"), str(BASELINE / "code")]
        from native_services import ensure_cpu_libraries
        ensure_cpu_libraries()
        from aggregate_campaign import aggregate
    summaries = []
    for head in HEADS:
        model_rows = [row for key, row in seen.items() if key[0] == head]
        for seed in ((MAIN_SEED,) if smoke else SEEDS):
            subset = [row for key, row in seen.items() if key[:2] == (head, seed)]
            if stage == "hugsim":
                detail = {k: statistics.mean(row["score"][k] for row in subset) for k in subset[0]["score"]}
            else:
                detail = aggregate(subset, output / f"{head}-{seed}", config)
            summaries.append({"model": head, "seed": seed, "rollouts": len(subset), **detail})
        if stage == "alpasim":
            aggregate(model_rows, output / f"{head}-all-seeds", config)
    metrics = ["hdscore"] if stage == "hugsim" else ["Scene Score (0-1)", "At-fault Incident Distance (km)"]
    write(output / "rollout-index.json", list(seen.values()))
    write(output / "acceptance.json", {"stage": stage, "smoke": smoke, "rows": summaries, "rollouts": len(seen),
          "by_model": {key: means(summaries, key) for key in metrics}, "main_seed": MAIN_SEED})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("nav-index", "nav-score", "alpasim", "hugsim"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--queries", type=Path, default=RESOURCES / "nav-queries.json")
    args = parser.parse_args()
    if args.stage == "nav-index":
        nav_index(args.input, args.queries, args.output)
    elif args.stage == "nav-score":
        write(args.output / "acceptance.json", describe_nav(args.input, args.smoke))
    else:
        finish_closed(args.input, args.stage, args.smoke, args.output)


if __name__ == "__main__":
    main()
