"""Reuse idle cores for the registered v2 seed shards and reduce copies separately."""

import argparse
import json
import os
from pathlib import Path
import sys
from time import monotonic

from pool_tasks import GROUP, QUEUE, ROOT, WORKSPACE, load

sys.path.insert(0, str(ROOT / "src"))
from v2 import mix_seeds
from v2 import score as runner


SEEDS = (20261121, 20261122, 20261123)
CANONICAL = ROOT / "results/v2"
BACKFILL = CANONICAL / "robustness-backfill"
STAGED = BACKFILL / "results/v2"


class ShardsAndCopyReady(Exception):
    pass


def verify_registered(name, expected_tail):
    ident = f"{GROUP}-{name}"
    task = load(QUEUE / "tasks" / f"{ident}.json")
    if task["id"] != ident or task["argv"][4:] != expected_tail or task["resources"]["gpus"] != 0:
        raise ValueError(f"Registered task identity changed before backfill: {ident}")
    for path, expected in task["code_files"].items():
        resolved = Path(path.replace("{workspace}", str(WORKSPACE)))
        if runner.digest(runner.file_bytes(resolved)) != expected:
            raise ValueError(f"Registered frozen file changed: {resolved}")
    return task


def verify_acceptance(folder):
    path = folder / "acceptance.json"
    if not path.is_file():
        return False
    doc = runner.read_json(path)
    if (doc["status"], doc["scenes"]) != ("accepted", runner.COUNTS["TEST"]):
        raise ValueError(f"Nonmatching seed acceptance at {path}")
    return True


def link(target, source):
    if target.is_symlink() and target.resolve() == source.resolve():
        return
    if target.exists() or target.is_symlink():
        raise ValueError(f"Conflicting staging link {target}")
    target.symlink_to(source, target_is_directory=True)


def prepare(seed, workers):
    name = f"dlc-qwen-test-{seed}"
    receipt = verify_registered(f"v2-qwen-test-seed{str(seed)[-2:]}", [
        "/bin/bash", "src/v2/run.sh", "--split", "TEST", "--seed", str(seed), "--workers", "64", "--name", name])
    regular, early = CANONICAL / name, STAGED / name
    if early.exists() and verify_acceptance(early):
        return
    if verify_acceptance(regular):
        link(early, regular)
        print(f"Seed {seed}: reusing complete canonical result", flush=True)
        return

    aggregate = runner.aggregate
    started = monotonic()

    def stage(output, groups, tokens, current_seed, split, smoke, run_hash):
        if (output, current_seed, split, smoke) != (regular, seed, "TEST", False):
            raise ValueError("Backfill runner resolved a different seed output")
        early.mkdir(parents=True, exist_ok=True)
        (early / "cache").mkdir(exist_ok=True)
        link(early / "raw", regular / "raw")
        protocol = runner.file_bytes(regular / "protocol.json")
        if runner.digest(protocol) != run_hash:
            raise ValueError("Canonical shard protocol changed")
        runner.atomic(early / "protocol.json", protocol)
        details = aggregate(early, groups, tokens, current_seed, split, smoke, run_hash)
        calls = sum(runner.read_json(regular / "raw" / f"{row['id']}.pkl.json")["native_calls"] for row in groups)
        copy = {**details, "status": "accepted", "scenes": len(tokens), "native_calls": calls,
                "protocol_sha256": run_hash, "seconds": monotonic() - started,
                "registered_task": receipt["id"], "canonical_raw_shards": str(regular / "raw"),
                "role": "early reduction copy of the registered immutable raw scores"}
        runner.atomic(early / "acceptance.json", runner.encoded(copy))
        print(f"Seed {seed}: accepted early reduction of {len(tokens)} scenes, {calls} singleton calls", flush=True)
        raise ShardsAndCopyReady

    previous = sys.argv
    runner.aggregate = stage
    sys.argv = [str(runner.__file__), "--split", "TEST", "--seed", str(seed), "--workers", str(workers), "--name", name]
    try:
        runner.main()
    except ShardsAndCopyReady:
        pass
    finally:
        runner.aggregate = aggregate
        sys.argv = previous
    if not verify_acceptance(early):
        raise ValueError("Seed backfill did not write the scientific early reduction receipt")


def main(workers):
    if os.environ.get("COMPUTE_POOL_TASK") != f"{GROUP}-v2-qwen-robust-backfill" or not 1 <= workers <= 32:
        raise ValueError("Use the project's bounded CPU backfill allocation")
    STAGED.mkdir(parents=True, exist_ok=True)
    primary = CANONICAL / f"dlc-qwen-test-{SEEDS[1]}"
    if not verify_acceptance(primary):
        raise ValueError("The original seed22 result is required")
    link(STAGED / primary.name, primary)
    for seed in (SEEDS[0], SEEDS[2]):
        prepare(seed, workers)

    verify_registered("v2-noise-coupling", ["{python}", "-B", "src/v2/mix_seeds.py"])
    mixed = STAGED / "mixed-seeds"
    mixed.mkdir(exist_ok=True)
    if not (mixed / "acceptance.json").is_file():
        (mixed / "cache").mkdir(exist_ok=True)
        for key in ("TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME", "NUMBA_CACHE_DIR"):
            os.environ[key] = str(mixed / "cache")
        mix_seeds.ROOT = BACKFILL
        mix_seeds.main()
    result = runner.read_json(mixed / "acceptance.json")
    if (result["status"], result["n"], result["seeds"]) != ("accepted", runner.COUNTS["TEST"], 3):
        raise ValueError("Incorrect early mixed-seed acceptance")
    print(f"Accepted early mixed-seed analysis at {mixed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, required=True)
    main(parser.parse_args().workers)
