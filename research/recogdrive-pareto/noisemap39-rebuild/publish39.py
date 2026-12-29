"""Publish anonymous R39 data-stage counters from an independent Git copy."""
import argparse
from collections import Counter
import datetime
import errno
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from review39 import atomic
from status39 import read_json

BRANCH = "research/recogdrive-experiments"
RESULTS = Path("research/recogdrive-pareto/noisemap39-results")
COUNT_FIELDS = ("scenes", "trajectories", "simulator_batches", "simulator_proposals", "gt_trajectories",
                "candidate_trajectories", "topology_known", "lane_permission_unknown", "native_physical_pass")


def summary(root, kind):
    files = list((root / "public" / (kind + "-parts")).glob("part-*.json"))
    counts = Counter()
    for path in files:
        result = read_json(path)
        for field in COUNT_FIELDS:
            if field in result:
                counts[field] += result[field]
    return dict(schema="r39-" + kind + "-progress-v1", completed_parts=len(files), total_parts=807,
                status="completed" if len(files) == 807 else "running", counts=dict(counts),
                unresolved_partial_parts=sum(not (root / "public" / (kind + "-parts") / path.name).exists()
                                             for path in (root / "public" / (kind + "-partial")).glob("part-*.json")),
                learned_scorer=False, new_model_calls=0)


def git(repo, *args, allow_failure=False):
    return subprocess.run(["git", "-C", str(repo), *args], check=not allow_failure)


def publish(out, repo, values):
    git(repo, "fetch", "origin", BRANCH)
    git(repo, "rebase", "FETCH_HEAD")
    paths = []
    for kind, result in values.items():
        relative = RESULTS / (kind + "-progress.json")
        atomic(repo / relative, result)
        paths.append(str(relative))
    allowed = [out / "public/stage.json", out / "public/rl-stage.json", out / "public/test-observation-roster.json",
               out / "public/final/completion.json"]
    for stage in ("sft", "rl"):
        allowed.extend(out / "public" / stage / name for name in (
            "progress.json", "completion.json", "selection.json", "configuration.json", "trainable-parameters.json"))
        for directory in ("checkpoints", "native-val", "capability", "gradients"):
            pattern = "batch-*.json" if stage == "rl" and directory == "checkpoints" else "step-*.json"
            allowed.extend((out / "public" / stage / directory).glob(pattern))
    allowed.extend((out / "public/rl/compute").glob("rank-*.json"))
    allowed.extend((out / "public/final/native-test").glob("step-*.json"))
    for source in allowed:
        relative = RESULTS / source.relative_to(out / "public")
        try:
            value = read_json(source)
        except FileNotFoundError:
            continue
        except OSError as error:
            if error.errno != errno.ESTALE:
                raise
            print("R39_PUBLIC_STATUS_DEFERRED", source.relative_to(out / "public"), flush=True)
            continue
        atomic(repo / relative, value)
        paths.append(str(relative))
    git(repo, "add", "--", *paths)
    changed = git(repo, "diff", "--cached", "--quiet", "--", *paths, allow_failure=True)
    if not changed.returncode:
        return
    git(repo, "commit", "-m", "R39: record data, joint SFT and multi-intent RL execution counters")
    for attempt in range(6):
        if git(repo, "push", "origin", "HEAD:" + BRANCH, allow_failure=True).returncode == 0:
            atomic(out / "private/published-data-progress.json", values)
            return
        git(repo, "fetch", "origin", BRANCH)
        git(repo, "rebase", "FETCH_HEAD")
    raise RuntimeError("R39 data publication remains pending")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--interval", type=int, default=900)
    args = parser.parse_args()
    with (args.out / "private/publisher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                values = {kind: summary(args.out, kind) for kind in ("state", "control")}
                publish(args.out, args.repo, values)
                print("R39_PUBLISHED_DATA", {k: v["completed_parts"] for k, v in values.items()}, flush=True)
                if (args.out / "private/PUBLICATION_FINISHED").exists():
                    return
            except Exception as error:
                print("R39_PUBLISH_ERROR", type(error).__name__, str(error), flush=True)
            # Interruptible short sleeps keep the publisher responsive without
            # holding any training/queue lock across the publication interval.
            deadline = time.monotonic() + args.interval
            while time.monotonic() < deadline:
                time.sleep(min(15, deadline - time.monotonic()))


if __name__ == "__main__":
    os.umask(0o077)
    main()
