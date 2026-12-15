"""Evaluate one selected DrivoR checkpoint with the pinned NAVHARD two-stage protocol."""

import argparse
import os
from pathlib import Path
from runpy import run_path
import subprocess
import sys
import time
from types import SimpleNamespace

from assets import BATCH4, EVAL_SEED, read, sha, write


HERE = Path(__file__).resolve().parent
EARLY = BATCH4 / "selection/early_test"


def run(selection_path, output, smoke):
    selection = read(selection_path)
    checkpoint = Path(selection["checkpoint"])
    ack = read(checkpoint / "accepted.json")
    assert selection["status"] == "PASS" and selection["seed"] == EVAL_SEED
    assert (selection["group"], selection["epoch"], selection["checkpoint_sha256"]) == (
        ack["group"], ack["epoch"], ack["state_sha256"])
    index = EARLY / "index"
    assets = read(index / "navhard-accepted.json")
    assert (assets["scenes"], assets["pairs"], assets["synthetic"]) == (5912, 225, 5462)
    assert sha(index / "navhard-cases.json") == assets["cases_sha256"]
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    if smoke:
        cmd = [sys.executable, "-B", str(HERE / "navhard_predict.py"), str(checkpoint), str(output),
               selection["group"], str(EVAL_SEED), "--smoke"]
        with (output / "predict.log").open("a") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
        cmd = [sys.executable, "-B", str(HERE / "navhard_score.py"), str(output), str(EVAL_SEED),
               "--workers", "2", "--smoke"]
        with (output / "score.log").open("a") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    else:
        benchmark = run_path(str(EARLY / "run.py"))
        main = benchmark["run"]
        main.__globals__.update(ROOT=HERE, DRIVER=sys.executable, output=lambda *args: output)
        main(SimpleNamespace(kind="navhard", group=selection["group"], epoch=selection["epoch"],
                             seed=EVAL_SEED, checkpoint=checkpoint, controller=None))
    result = read(output / "v2/accepted.json")
    count = len(read(output / "cases.json")) if smoke else 5912
    assert (result["seed"], result["coverage"], result["pairs"], result["split"]) == (
        EVAL_SEED, count, 1 if smoke else 225, "NAVHARD")
    write(output / "accepted.json", dict(result, status="PASS", group=selection["group"],
          epoch=selection["epoch"], checkpoint=str(checkpoint), checkpoint_sha256=ack["state_sha256"],
          proposal_count=64, evaluated_trajectories=1, seconds=time.monotonic() - start,
          input_manifest_sha256=assets["cases_sha256"], node=os.uname().nodename))
    print(output / "accepted.json", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("selection", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    run(a.selection, a.output, a.smoke)
