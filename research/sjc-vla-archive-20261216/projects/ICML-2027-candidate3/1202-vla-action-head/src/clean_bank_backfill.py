"""Fill a bounded number of native TRAIN blocks under the formal task's locks and seal."""

import argparse
import fcntl
import multiprocessing
import os
from pathlib import Path
from time import monotonic

import numpy as np

import clean_bank as bank
import clean_bank_full as full
import clean_bank_score as scorer


BLOCK_SIZE = 32
VERIFY = 1


def bind(panel, version):
    manifest = bank.ROOT / f"{panel}.json"
    plan = bank.score.read(bank.EVIDENCE / "full-expansion-plan.json")
    choices = bank.ROOT / "TRAIN-candidates.npz"
    vocabulary = bank.ROOT / "BANK.npz"
    ordered = bank.score.read(manifest)
    tokens = ordered["tokens"]
    if (ordered["split"] != "TRAIN" or len(tokens) != plan["new_train_shards"][panel] or len(set(tokens)) != len(tokens) or
            bank.score.digest(manifest) != plan["new_train_manifest_sha256"][panel] or
            bank.score.digest(choices) != plan["train_candidates_sha256"] or
            bank.score.digest(vocabulary) != plan["codebook_sha256"]):
        raise ValueError("Formal TRAIN inputs changed after sharding")
    prior = bank.score.read(bank.ROOT / f"{version}-TRAIN-20k/seal.json")
    source = {str(Path(module.__file__)): bank.score.digest(Path(module.__file__)) for module in (bank, scorer, bank.score)}
    if (source != prior["source"] or prior["version"] != version or prior["split"] != "TRAIN" or prior["interval"] != bank.INTERVAL or
            prior["candidates_sha256"] != plan["train_candidates_sha256"] or prior["codebook_sha256"] != plan["codebook_sha256"]):
        raise ValueError("Current scorer differs from the frozen 20k identity")
    # Keep the official block size and singleton check used by clean_bank_full.run_panel.
    identity = {key: prior[key] for key in full.JOIN_KEYS} | {
        "panel": str(manifest.resolve()), "panel_sha256": plan["new_train_manifest_sha256"][panel],
        "block": BLOCK_SIZE, "verify": VERIFY}
    catalogue, _, _ = bank.score.population("TRAIN", version)
    with np.load(choices, allow_pickle=False) as data:
        indices = {t: i for i, t in enumerate(data["token"].tolist())}
        candidates = data["candidate_ids"][[indices[t] for t in tokens]]
    if candidates.shape != (len(tokens), bank.K) or (candidates < 0).any() or (candidates >= bank.CLUSTERS).any() or (
            np.diff(np.sort(candidates, axis=1), axis=1) == 0).any():
        raise ValueError("Changed physical actions for the frozen TRAIN rows")
    rows = [(token, catalogue[token], ids) for token, ids in zip(tokens, candidates, strict=True)]
    return identity, rows, vocabulary


def calculate(task):
    offset, subset, version = task
    return offset, subset, scorer.score_block(subset, version, "TRAIN", VERIFY)


def commit(output, token_offset, subset, result, seal_sha256, version):
    archive, sidecar = scorer.paths(output, token_offset)
    tokens = [row[0] for row in subset]
    if sidecar.exists():
        raise ValueError(f"Block {sidecar} was already published under the held lock")
    metrics, summary = result
    names = scorer.V2_FIELDS if version == "v2.2" else bank.score.V1_FIELDS
    bank.save_npz(archive, token=tokens, candidate_ids=np.stack([row[2] for row in subset]), metrics=metrics, metric_names=names)
    bank.score.dump(sidecar, {"tokens": tokens, "seal_sha256": seal_sha256, "sha256": bank.score.digest(archive), **summary})
    if scorer.accepted(output, token_offset, tokens, seal_sha256) is None:
        raise ValueError(f"Formal scorer cannot reuse committed block {sidecar}")
    return summary


def fill(args, deadline, identity, rows, vocabulary):
    root = bank.ROOT / f"{args.version}-{args.panel}"
    root.mkdir(parents=True, exist_ok=True)
    with (bank.ROOT / f".{args.panel}.lock").open("a") as panel_lock, (root / "run.lock").open("a") as run_lock:
        try:
            fcntl.flock(panel_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"status": "BUSY", "reason": "formal panel or version already running", "new_blocks": 0, "new_scenes": 0}
        seal_path = root / "seal.json"
        if seal_path.is_file():
            if bank.score.read(seal_path) != identity:
                raise ValueError("Existing scorer seal does not match the deterministic formal task")
        else:
            bank.score.dump(seal_path, identity)
        seal_sha256 = bank.score.digest(seal_path)
        if (root / "complete.json").is_file():
            return {"status": "PASS", "new_blocks": 0, "new_scenes": 0, "reason": "formal shard already complete",
                    "seal_sha256": seal_sha256}
        pending = []
        previous = 0
        for offset in range(0, len(rows), BLOCK_SIZE):
            subset = rows[offset:offset + BLOCK_SIZE]
            if scorer.accepted(root, offset, [r[0] for r in subset], seal_sha256) is None:
                if len(pending) < args.blocks:
                    pending.append((offset, subset, args.version))
            else:
                previous += len(subset)
        finished = []
        offsets = []
        covered = 0
        if pending and monotonic() < deadline:
            spawn = multiprocessing.get_context("spawn")
            with spawn.Pool(processes=min(args.workers, len(pending)), initializer=scorer.initialize,
                            initargs=(args.version, "TRAIN", vocabulary)) as pool:
                outcomes = pool.imap_unordered(calculate, pending)
                while len(finished) < len(pending) and (remaining := deadline - monotonic()) > 0:
                    try:
                        offset, subset, result = outcomes.next(timeout=remaining)
                    except multiprocessing.TimeoutError:
                        break
                    finished.append(commit(root, offset, subset, result, seal_sha256, args.version))
                    covered += len(subset)
                    offsets.append(offset)
                    bank.score.dump(root / "progress.json", {"tokens": previous + covered, "total": len(rows),
                                                               "candidate_count": bank.K})
        if bank.score.digest(seal_path) != seal_sha256:
            raise ValueError("Formal scorer seal changed while holding both locks")
        return {"status": "PASS", "formal_output": str(root), "seal_sha256": seal_sha256, "prior_scenes": previous,
                "new_blocks": len(finished), "new_scenes": covered, "new_candidate_labels": covered * bank.K,
                "verified_native_singletons": sum(item["native_verified"] for item in finished),
                "max_native_error": max((item["max_abs_error"] for item in finished), default=None),
                "offsets": sorted(offsets), "requested_pending_blocks": len(pending),
                "suspended_after_budget": len(finished) < len(pending), "formal_completion_marker_written": False}


def main(args):
    started = monotonic()
    affinity = len(os.sched_getaffinity(0))
    if not (1 <= args.workers < affinity and 1 <= args.blocks <= 64 and 30 <= args.seconds <= 210):
        raise ValueError("Limit backfill workers by effective affinity and use at most 210 seconds")
    identity, rows, vocabulary = bind(args.panel, args.version)
    if args.dry_run:
        print({"status": "PASS", "candidate_rows": len(rows), "scoring_identity": identity})
        return
    if args.receipt is None or not args.receipt.resolve().is_relative_to(bank.EVIDENCE) or args.receipt.exists():
        raise ValueError("Provide a new receipt under task evidence/clean_bank")
    proof = fill(args, started + args.seconds, identity, rows, vocabulary)
    record = proof | {"panel": args.panel, "version": args.version, "workers": args.workers,
                      "cpu_affinity": affinity, "elapsed_seconds": monotonic() - started, "wall_budget_seconds": args.seconds}
    bank.score.dump(args.receipt, record)
    print(record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, choices=full.SHARDS)
    parser.add_argument("--version", required=True, choices=full.VERSIONS)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--blocks", type=int, default=32)
    parser.add_argument("--seconds", type=int, default=195)
    parser.add_argument("--receipt", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    main(parser.parse_args())
