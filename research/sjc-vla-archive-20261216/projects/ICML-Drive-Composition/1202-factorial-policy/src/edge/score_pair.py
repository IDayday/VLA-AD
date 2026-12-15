"""Run the study's singleton NAVSIM scorer on the accepted paired Edge plans."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import sys
from time import monotonic

from predict_pair import MODEL, ROOT, SEED, load_rank

sys.path.insert(0, str(ROOT / "src"))
from inputs_v1 import digest, file_bytes, read_json, selected_rows
from score_v1 import OFFICIAL_WRAPPER, atomic_bytes, encode, init_worker, make_progress, score_scene


def score_rank(item):
    source, prediction, rank_rows, output, protocol = item
    started = monotonic()
    bytes_before = file_bytes(prediction)
    if digest(bytes_before) != source["trajectory_sha256"]:
        raise ValueError(f"Prediction changed after acceptance in {prediction}")
    expected = [[row["token"], row["log_name"]] for row in rank_rows]
    base, sft = load_rank(prediction, expected, bytes_before)
    score_path = output / "scores" / f"rank-{source['rank']:03d}.jsonl"
    receipt_path = score_path.with_suffix(".json")
    identity = {"protocol_sha256": protocol["sha256"], "prediction_sha256": source["trajectory_sha256"],
                "scenes": len(rank_rows)}
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        if any(receipt[k] != v for k, v in identity.items()) or receipt["score_sha256"] != digest(file_bytes(score_path)):
            raise ValueError(f"Incompatible prior score receipt at {receipt_path}")
        return receipt

    sources = {label: {"model": name, "path": str(prediction), "sha256": source["trajectory_sha256"],
                       "seed": SEED, "expert_noise_sha256": source["common_initial_noise_sha256"]}
               for label, name in zip(("a", "b"), MODEL, strict=True)}
    scores = [score_scene(row, a[:8], b[:8], a[8:], b[8:], sources, protocol)
              for row, a, b in zip(rank_rows, base, sft, strict=True)]
    payload = b"".join(encode(score) for score in scores)
    receipt = {**identity, "candidates": sum(len(score["scores"]) for score in scores),
               "score_sha256": digest(payload), "seconds": monotonic() - started}
    atomic_bytes(score_path, payload)
    atomic_bytes(receipt_path, encode(receipt))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "results") or not 1 <= args.workers <= len(os.sched_getaffinity(0)):
        raise ValueError("Outputs must be under task results and workers must fit the CPU allocation")

    design_data = file_bytes(args.design)
    plan = json.loads(design_data)
    accepted_data = file_bytes(args.predictions / "ACCEPTED.json")
    prediction_receipt = json.loads(accepted_data)
    expected = ("accepted", SEED, digest(design_data), plan["split"], len(plan["rows"]))
    keys = ("status", "seed", "design_sha256", "split", "scenes")
    if tuple(prediction_receipt[key] for key in keys) != expected:
        raise ValueError("Prediction acceptance does not match the frozen paired design")
    roster, binding_hash = selected_rows(plan["split"], tokens=[r[0] for r in plan["rows"]])
    if any(row["log_name"] != spec[1] for row, spec in zip(roster, plan["rows"], strict=True)):
        raise ValueError("Official scoring observation and generation observations have different log identities")

    protocol = {"protocol": "NAVSIM v1.1 official singleton PDMS", "split": plan["split"], "seed": SEED,
                "models": ["edge-base", "edge-g2-epoch4"], "extend": True,
                "prediction_acceptance_sha256": digest(accepted_data), "design_sha256": digest(design_data),
                "scoring_binding_sha256": binding_hash, "scenes": len(roster),
                "code_sha256": {path.name: digest(file_bytes(path)) for path in (
                    Path(__file__), ROOT / "src/score_v1.py", ROOT / "src/inputs_v1.py", ROOT / "src/operators.py",
                    OFFICIAL_WRAPPER / "score.py")}}
    protocol["sha256"] = digest(encode(protocol))
    score_dir = output / "scores"
    score_dir.mkdir(parents=True, exist_ok=True)
    manifest = output / "protocol.json"
    if manifest.is_file() and file_bytes(manifest) != encode(protocol):
        raise ValueError(f"Protocol already fixed to different inputs at {manifest}")
    atomic_bytes(manifest, encode(protocol))
    cache = output / "cache"
    cache.mkdir(exist_ok=True)
    os.environ.update(CUDA_VISIBLE_DEVICES="", XDG_CACHE_HOME=str(cache), NUMBA_CACHE_DIR=str(cache / "numba"),
                      MPLCONFIGDIR=str(cache / "matplotlib"), TMPDIR=str(cache))

    rank_count = prediction_receipt["world"]
    if {src["rank"] for src in prediction_receipt["ranks"]} != set(range(rank_count)):
        raise ValueError("Invalid rank roster")
    jobs = [(source, args.predictions / f"rank-{source['rank']:03d}.npz", roster[source["rank"]::rank_count],
             output, protocol) for source in prediction_receipt["ranks"]]
    n, candidates = 0, 0
    started = monotonic()
    progress = make_progress()
    progress(0, len(roster))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork"),
                             initializer=init_worker, initargs=(cache,)) as pool:
        for receipt in pool.map(score_rank, jobs):
            n += receipt["scenes"]
            candidates += receipt["candidates"]
            progress(n, len(roster))
            print(f"{n}/{len(roster)} scored in {monotonic() - started:.1f}s", flush=True)
    if n != len(roster) or candidates != 13 * n:
        raise ValueError("Unexpected PDM factorial coverage")
    summary = {"status": "accepted", "protocol_sha256": protocol["sha256"], "scenes": n,
               "candidates": candidates, "shards": rank_count, "wall_seconds": monotonic() - started}
    atomic_bytes(output / "acceptance.json", encode(summary))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
