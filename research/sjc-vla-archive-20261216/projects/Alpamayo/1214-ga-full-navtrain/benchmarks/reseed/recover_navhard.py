"""Resume the failed G5 NAVHARD seed with verified shards and a smaller scorer pool."""

import argparse
from pathlib import Path
from runpy import run_path
import shutil

import numpy as np
import pandas as pd

from assets import BATCH4, EVAL_SEED, ROOT, read, sha, write


EARLY = BATCH4 / "selection/early_test"
SCORER_WORKERS = 16
SELECTION = ROOT / "records/benchmark-selected-g5.json"


def prepare(source, output):
    choice = read(SELECTION)
    metadata = dict(choice, seed=EVAL_SEED, selection_seed=choice["seed"], selection_receipt=str(SELECTION))
    assert (choice["group"], choice["epoch"], choice["seed"], EVAL_SEED) == ("g5", 10, 20261122, 20261126)
    assert read(source / "evaluation-input.json") == metadata
    identity = read(source / "identity.json")
    assert (identity["seed"], identity["kind"], identity["group"], identity["epoch"], identity["checkpoint"],
            identity["candidates"]) == (EVAL_SEED, "navhard", "g5", 10, choice["checkpoint"], 1)
    cases = read(EARLY / "index/navhard-cases.json")
    assert len(cases) == 5912
    reused = {}
    for batch_type, ext in (("pred", ".npz"), ("v2", ".pkl")):
        destination = output / batch_type
        destination.mkdir(parents=True, exist_ok=True)
        verified = {}
        for file in sorted((source / batch_type).glob(f"[0-9][0-9][0-9][0-9][0-9]{ext}")):
            offset = int(file.stem) * 32
            tokens = [row["token"] for row in cases[offset:offset + 32]]
            assert tokens
            if batch_type == "pred":
                with np.load(file, allow_pickle=False) as pred:
                    assert pred["seed"].item() == EVAL_SEED and pred["token"].tolist() == tokens
                    assert pred["plan"].shape == (len(tokens), 8, 3) and np.isfinite(pred["plan"]).all()
                    assert pred["selected_index"].shape == (len(tokens),) and (pred["selected_index"] >= 0).all()
                    assert (pred["selected_index"] < 64).all()
            else:
                assert file.with_suffix(".npz").name in reused["pred"]
                frame = pd.read_pickle(file)
                assert frame.token.tolist() == tokens and frame.seed.eq(EVAL_SEED).all()
            target = destination / file.name
            if not target.exists():
                temp = target.with_suffix(".copying")
                shutil.copy2(file, temp)
                temp.replace(target)
            verified[file.name] = sha(file)
            assert sha(target) == verified[file.name]
        reused[batch_type] = verified
    write(output / "evaluation-input.json", metadata)
    write(output / "resume-inputs.json", dict(status="PASS", source=str(source), seed=EVAL_SEED,
                                               checkpoint_sha256=choice["checkpoint_sha256"], reused=reused,
                                               workers=SCORER_WORKERS))


def run(output):
    proof = read(output / "resume-inputs.json")
    choice = read(SELECTION)
    assert (proof["status"], proof["seed"], proof["checkpoint_sha256"], proof["workers"]) == (
        "PASS", EVAL_SEED, choice["checkpoint_sha256"], SCORER_WORKERS)
    for directory, blocks in proof["reused"].items():
        for name, digest in blocks.items():
            assert sha(output / directory / name) == digest

    # Keep the normal 16-card inference and scoring pipeline, changing only the scorer worker count.
    native = run_path(str(ROOT / "benchmarks/navhard_run.py"))["run"]

    def upstream_with_worker_limit(path):
        assert Path(path) == EARLY / "run.py"
        upstream = run_path(str(path))
        launch = upstream["launch"]

        def launch_with_limit(children, directory, name, command, cpus, device=""):
            if name == "score-v2":
                command = (*command, "--workers", SCORER_WORKERS)
            launch(children, directory, name, command, cpus, device)

        upstream["run"].__globals__["launch"] = launch_with_limit
        return upstream

    native.__globals__["run_path"] = upstream_with_worker_limit
    native(output / "evaluation-input.json", output, False)
    path = output / "accepted.json"
    result = read(path)
    assert (result["status"], result["seed"], result["coverage"], result["pairs"], result["epoch"],
            result["checkpoint_sha256"]) == ("PASS", EVAL_SEED, 5912, 225, choice["epoch"], choice["checkpoint_sha256"])
    scores = {metric: result[metric] for metric in ("value", "stage1", "stage2")}
    write(output / "reseed-verified.json", dict(status="PASS", benchmark="navhard", group=choice["group"],
          epoch=choice["epoch"], seed=EVAL_SEED, checkpoint=choice["checkpoint"],
          checkpoint_sha256=choice["checkpoint_sha256"], selection_seed=choice["seed"], selection_receipt=str(SELECTION),
          coverage=result["coverage"], scores=scores, receipt=str(path)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prepare-from", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.prepare_from is None:
        run(output)
    else:
        prepare(args.prepare_from.resolve(strict=True), output)
