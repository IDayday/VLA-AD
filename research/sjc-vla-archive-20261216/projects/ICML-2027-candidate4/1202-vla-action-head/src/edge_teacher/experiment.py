"""Run the registered teacher-transfer experiment, accepting immutable stages before each dependency."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from transfer import ROOT, TASK, read, sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--branch", required=True, choices=["release", "sft-g2", "recog"])
    p.add_argument("--features", type=Path)
    p.add_argument("--workers", type=int, default=36)
    p.add_argument("--cohort", choices=["fit", "full-fit"], default="fit")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    os.chdir(TASK)
    root = ROOT / f"{args.branch}-{args.cohort}{'-smoke' if args.smoke else ''}"
    root.mkdir(parents=True, exist_ok=True)
    controls = ["--branch", args.branch, "--cohort", args.cohort]
    if args.features:
        controls.extend(["--features", str(args.features)])
    if args.smoke:
        controls.append("--smoke")
    model = TASK / "src/edge_teacher/transfer.py"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="6", OMP_NUM_THREADS="6", MKL_NUM_THREADS="6")
    single = dict(env, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    def step(*arguments):
        subprocess.run([sys.executable, "-B", str(model), *arguments, *controls], check=True, env=env)
    with (root / ".execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (root / "fit.json").is_file():
            step("fit")
        proof = read(root / "fit.json")
        if proof["head_sha256"] != sha(root / "head.npz"):
            raise ValueError("Stored transfer head no longer matches the source fit")
        for stage in ("design", "confirm"):
            folder = root / stage
            if not (folder / "commands.json").is_file():
                step("emit", "--stage", stage)
            commands = folder / "commands.npz"
            if read(folder / "commands.json")["sha256"] != sha(commands):
                raise ValueError("Changed predictions before scoring")
            destination = folder / "native-v1"
            if not (destination / "complete.json").is_file():
                temporary = folder / ("native-v1-" + uuid4().hex)
                subprocess.run([sys.executable, "-B", "src/score_candidates.py", "--protocol", "v1", "--split", "TRAIN",
                                "--input", str(commands), "--output", str(temporary), "--workers", str(args.workers),
                                "--batch-size", "64", "--verify-per-scene", "1"], check=True, env=single)
                temporary.rename(destination)
            if read(destination / "complete.json")["input_sha256"] != sha(commands):
                raise ValueError("The official scoring input has changed")
            if stage == "design" and not (root / "selected.json").is_file():
                step("select")
        if not (root / "confirm/summary.json").is_file():
            step("summarize")
        print(read(root / "confirm/summary.json")["comparisons"], flush=True)


if __name__ == "__main__":
    main()
