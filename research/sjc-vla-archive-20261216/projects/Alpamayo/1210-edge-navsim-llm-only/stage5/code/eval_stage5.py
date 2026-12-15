"""Score a stage-five frozen, trajectory-only checkpoint with the baseline runner."""

import argparse
from pathlib import Path

import run_evaluation

from screen import BATCH4, PROJECT, STAGE, read, write
from stage5_state import checkpoint_files, checkpoint_receipt
from verify_frozen import verify


def evaluate(checkpoint, epoch, output, smoke=False):
    evaluation = STAGE / "work/evaluation"
    (evaluation / "runtime/mpl").mkdir(parents=True, exist_ok=True)
    for name, target in {"index": BATCH4 / "selection/index", "code": STAGE.parent / "code"}.items():
        link = evaluation / name
        try:
            link.symlink_to(target, target_is_directory=True)
        except FileExistsError:
            if link.resolve() != target:
                raise RuntimeError(f"Wrong evaluator link: {link}")
    run_evaluation.SEL = evaluation
    return run_evaluation.run("edge-frozen-vision", epoch, checkpoint, "TEST", output,
                              workers_per_card=1 if smoke else 4, smoke=smoke, seed=20261121)


def from_epoch(run, epoch):
    row = read(run / "train" / f"epoch-{epoch:02}.json")
    checkpoint = Path(row["checkpoint"])
    if (row["status"], row["epoch"], row["world_size"]) != ("PASS", epoch, 48):
        raise ValueError("NAVTEST requires the corresponding accepted 48-card checkpoint")
    files = checkpoint_receipt(checkpoint, 48)
    if len(files) != len(checkpoint_files(48)) or row["files"] != files:
        raise ValueError(f"NAVTEST checkpoint is incomplete or changed: {checkpoint}")
    frozen = verify(PROJECT / "public/models/Alpamayo2-Edge", checkpoint)
    output = run / "navtest" / f"epoch-{epoch:02}"
    scores = evaluate(checkpoint, epoch, output)
    if any((scores[version]["coverage"], scores[version]["seed"]) != (12146, 20261121)
           for version in ("v1", "v2")):
        raise ValueError(f"Unexpected NAVTEST coverage at epoch {epoch}: {scores}")
    write(run / f"navtest-epoch-{epoch:02}.json", dict(status="PASS", epoch=epoch, step=row["step"],
          checkpoint=str(checkpoint), coverage=12146, seed=20261121, pdms=scores["v1"]["value"],
          epdms=scores["v2"]["value"], frozen=frozen, acceptance=str(output / "accepted.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_or_checkpoint", type=Path)
    parser.add_argument("epoch", type=int)
    parser.add_argument("--smoke-output", type=Path)
    args = parser.parse_args()
    if args.smoke_output:
        print(evaluate(args.run_or_checkpoint, args.epoch, args.smoke_output, smoke=True), flush=True)
    else:
        from_epoch(args.run_or_checkpoint, args.epoch)
