"""Verify and join the clean action-bank partitions and repeated-action controls."""

import argparse
import json
from pathlib import Path

import numpy as np

from score_candidates import PARITY_TOLERANCE, V1_METRICS, V2_METRICS
from score_pack import TASK, digest, encode, read, write_array, write_bytes


VERSIONS = {"v1": V1_METRICS, "v2": V2_METRICS}


def load_scored(path, source, protocol, split, bank_sha):
    receipt_path = path / "complete.json"
    receipt = json.loads(read(receipt_path))
    metrics = VERSIONS[protocol]
    if (receipt["protocol"], receipt["split"], tuple(receipt["metric_names"]),
        receipt["input_sha256"], receipt["bank_sha256"]) != (protocol, split, metrics, digest(source), bank_sha):
        raise ValueError(f"Score shard has unexpected provenance: {path}")
    required = {"tokens.npy", "candidate_ids.npy", "metrics.npy", "per-scene.jsonl"}
    if set(receipt["files_sha256"]) != required:
        raise ValueError(f"Score shard receipt is incomplete: {path}")
    if any(digest(path / name) != hashed for name, hashed in receipt["files_sha256"].items()):
        raise ValueError(f"Score shard file hash failed: {path}")
    ids = np.load(path / "candidate_ids.npy", mmap_mode="r", allow_pickle=False)
    tokens = np.load(path / "tokens.npy", mmap_mode="r", allow_pickle=False)
    values = np.load(path / "metrics.npy", mmap_mode="r", allow_pickle=False)
    with np.load(source, allow_pickle=False) as plan:
        if not (np.array_equal(plan["tokens"], tokens) and np.array_equal(plan["candidate_ids"], ids)):
            raise ValueError(f"Score shard doesn't match input token/action order: {path}")
    if ids.shape != (receipt["scenes"], receipt["candidates_per_scene"]) or values.shape != (*ids.shape, len(metrics)):
        raise ValueError(f"Unexpected array shape at {path}")
    if not np.isfinite(values).all() or receipt["verified"] < len(tokens) or max(receipt["max_error_by_metric"].values()) >= PARITY_TOLERANCE:
        raise ValueError(f"Score shard did not satisfy coverage and parity: {path}")
    return values, receipt


def assemble(args):
    source = args.input.resolve()
    scores = args.scores.resolve()
    output = args.output.resolve()
    if not output.is_relative_to(TASK) or output == TASK or output.exists():
        raise ValueError("Choose a new output directory under this task")
    plan_path = source / "complete.json"
    plan = json.loads(read(plan_path))
    if plan["status"] != "prepared" or any(digest(source / name) != signature for name, signature in plan["files_sha256"].items()):
        raise ValueError("Clean bank/menu plan was modified")
    bank_sha = plan["files_sha256"]["BANK.npz"]
    all_receipts = {}
    arrays = {}
    for protocol, names in VERSIONS.items():
        for split, shards in plan["score_shards"].items():
            with np.load(source / f"{split}.npz", allow_pickle=False) as panel:
                tokens, ids = panel["tokens"], panel["candidate_ids"]
            pieces = []
            receipts = []
            end = 0
            for spec in shards:
                input_path = source / spec["name"]
                paths = scores / protocol / input_path.stem
                piece, receipt = load_scored(paths, input_path, protocol, split, bank_sha)
                with np.load(input_path, allow_pickle=False) as planned_shard:
                    sl = slice(spec["row_start"], spec["row_stop"])
                    if sl.start != end or len(piece) != spec["count"] or sl.stop - sl.start != len(piece):
                        raise ValueError(f"Gap in shards of {protocol}/{split}")
                    if not (np.array_equal(tokens[sl], planned_shard["tokens"]) and np.array_equal(ids[sl], planned_shard["candidate_ids"])):
                        raise ValueError("Shard tokens or candidate IDs disagree with master plan")
                    end = sl.stop
                pieces.append(piece)
                receipts.append(receipt)
            if end != len(tokens):
                raise ValueError("Score shards end before the planned cohort ends")
            values = np.concatenate(pieces)
            source_control = source / f"{split}-controls.npz"
            repeat, repeat_receipt = load_scored(scores / protocol / source_control.stem, source_control, protocol, split, bank_sha)
            with np.load(source_control, allow_pickle=False) as check:
                selected = check["rows"]
                expected_ids = check["candidate_ids"]
                if not np.array_equal(tokens[selected], check["tokens"]):
                    raise ValueError("Control rows do not line up with master tokens")
                same_action = ids[selected, :, None] == expected_ids[:, None, :]
                if not np.all(same_action.sum(axis=1) == 1):
                    raise ValueError("A repeated action is absent or duplicated in main labels")
                slots = same_action.argmax(axis=1)
                expected = values[selected[:, None], slots]
            error = np.abs(repeat - expected).max(axis=(0, 1))
            if error.max() >= PARITY_TOLERANCE:
                raise ValueError(f"Repeated-action reproducibility failed for {protocol}/{split}: {error}")
            key = f"{protocol}-{split}"
            arrays[key] = values
            all_receipts[key] = {"scenes": len(tokens), "candidates_per_scene": ids.shape[1], "metric_names": names,
                                 "singleton_checks": sum(r["verified"] for r in receipts) + repeat_receipt["verified"],
                                 "repeated_actions_checked": repeat.shape[0] * repeat.shape[1],
                                 "max_repeated_error_by_metric": dict(zip(names, error.tolist())),
                                 "max_singleton_delta": max(max(r["max_error_by_metric"].values()) for r in [*receipts, repeat_receipt])}
    output.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for key, values in arrays.items():
        path = output / f"{key}.npy"
        write_array(path, values)
        hashes[path.name] = digest(path)
    result = {"status": "complete", "menu_plan": str(source), "menu_plan_sha256": digest(plan_path),
              "score_root": str(scores), "files_sha256": hashes, "cohorts": all_receipts}
    write_bytes(output / "complete.json", encode(result))
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    assemble(parser.parse_args())


if __name__ == "__main__":
    main()
