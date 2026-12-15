"""Evaluate an already selected checkpoint using one supplemental seed."""
import argparse
from pathlib import Path
import subprocess
import sys

from assets import EVAL_SEED, ROOT, read, write


def run(kind, seed, selection, output, smoke=False):
    assert seed == EVAL_SEED
    choice = read(selection)
    checkpoint = Path(choice["checkpoint"])
    proof = read(checkpoint / "accepted.json")
    group = choice["group"]
    assert (choice["status"], choice["seed"], choice["epoch"], group, choice["checkpoint_sha256"]) == (
        "PASS", 20261122, proof["epoch"], proof["group"], proof["state_sha256"]
    )
    output.mkdir(parents=True, exist_ok=True)
    if kind == "navtest":
        args = [ROOT / "eval-pipeline/run.py", checkpoint, output]
        if smoke:
            args.extend(("--limit", 16, "--workers-per-gpu", 1, "--cpu-workers", 4, "--shard-size", 4))
    else:
        seed_receipt = output / "evaluation-input.json"
        metadata = dict(choice, seed=seed, selection_seed=choice["seed"], selection_receipt=str(selection))
        if seed_receipt.exists():
            assert read(seed_receipt) == metadata
        else:
            write(seed_receipt, metadata)
        args = [ROOT / "benchmarks/navhard_run.py", seed_receipt, output]
        if smoke:
            args.append("--smoke")
    subprocess.run([sys.executable, "-B", *map(str, args)], check=True)
    raw = output / "accepted.json"
    result = read(raw)
    assert result["status"] == "PASS"
    if kind == "navtest":
        identity = result["identity"]
        coverage = result["groups"][group]["coverage"]
        assert (identity["seed"], identity["state"], identity["groups"], identity["total"]) == (
            seed, choice["checkpoint_sha256"], [group], coverage)
        assert coverage == (16 if smoke else 12146)
        for version, metric in ((1, "pdms"), (2, "epdms")):
            v = read(output / f"navsim-v{version}/accepted.json")
            assert v["status"] == "PASS" and v["prediction_identity"] == identity
            assert v["groups"][group]["value"] == result["groups"][group][metric]
        scores = {metric: result["groups"][group][metric] for metric in ("pdms", "epdms")}
    else:
        coverage = result["coverage"]
        assert (result["seed"], result["checkpoint_sha256"], result["group"], result["pairs"]) == (
            seed, choice["checkpoint_sha256"], group, 1 if smoke else 225)
        if not smoke:
            assert coverage == 5912
        scores = {metric: result[metric] for metric in ("value", "stage1", "stage2")}
    verified = dict(status="PASS", benchmark=kind, group=group, epoch=choice["epoch"], seed=seed,
                    checkpoint=str(checkpoint), checkpoint_sha256=choice["checkpoint_sha256"], selection_seed=20261122,
                    selection_receipt=str(selection), coverage=coverage, scores=scores, receipt=str(raw))
    write(output / "reseed-verified.json", verified)
    print(output / "reseed-verified.json", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("navtest", "navhard"))
    p.add_argument("seed", type=int, choices=(20261123, 20261126))
    p.add_argument("selection", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    run(args.kind, args.seed, args.selection.resolve(strict=True), args.output.resolve(), args.smoke)
