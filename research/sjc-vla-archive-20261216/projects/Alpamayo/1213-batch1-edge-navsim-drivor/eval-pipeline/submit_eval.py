"""Replace only unclaimed evaluation tasks using the worker's atomic claim fence."""

import argparse
from pathlib import Path
import sys

from assets import ROOT


FACILITY = ROOT.parent.parent / "compute-pool"
sys.path.insert(0, str(FACILITY))
from poollib.common import Pool, atomic, read, stamp
from poollib.queue import submit


PREFIX = "edge1213-drivor-b1"
HERE = Path(__file__).resolve().parent
RECEIPT = ROOT / "records/formal-submission.json"
DSW = ROOT / "runs/eval-pipeline-dsw-g34/accepted.json"
SMOKE = ROOT / "runs/eval-pipeline-smoke16/accepted.json"
GATE = ROOT / "records/eval-pipeline-cutover.json"


def submit_evaluation(pool, ident, argv, *, gpu, priority, gates):
    present = pool.path / "tasks" / f"{ident}.json"
    if present.exists():
        return ident
    code = [ROOT / "code-fast/data.py", *sorted((ROOT / "code").glob("*.py")),
            ROOT / "code/environment.sh", HERE / "run.py", HERE / "predict.py"]
    submit(pool, ["/bin/bash", str(HERE / "run.sh"), *map(str, argv)],
           128 if gpu else 34, 640 if gpu else 80, gpu, ident, PREFIX, priority,
           cwd=str(ROOT), labels={"mode": "production"},
           requires_status=[dict(path=str(path), status="PASS") for path in gates],
           code_files=[str(path) for path in code], timeout_seconds=14400)
    return ident


def reserve(pool, ident):
    catalog = pool.path / "tasks" / f"{ident}.json"
    fence = pool.path / "claims" / ident
    marker = fence / "MIGRATION.json"
    if marker.exists():
        return read(marker).get("group") == PREFIX
    if not catalog.exists() or (pool.path / "results" / f"{ident}.json").exists():
        return False
    try:
        fence.mkdir()
    except FileExistsError:
        return False
    atomic(marker, dict(task=ident, group=PREFIX, time=stamp(), reason="Replace unclaimed evaluation"),
           exclusive=True)
    return True


def archive(pool, ident, replacement):
    catalog = pool.path / "tasks" / f"{ident}.json"
    fence = pool.path / "claims" / ident
    assert read(fence / "MIGRATION.json")["group"] == PREFIX
    assert not (fence / "OWNER.json").exists()
    assert not (pool.path / "results" / f"{ident}.json").exists()
    destination = pool.path / "archive" / f"{PREFIX}-paired-eval" / catalog.name
    destination.parent.mkdir(exist_ok=True)
    if catalog.exists():
        target = read(catalog)
        assert target["group"] == PREFIX and target["id"] == ident
        assert not destination.exists()
        catalog.rename(destination)
    assert destination.is_file()
    atomic(fence / "REPLACED.json", dict(time=stamp(), previous=ident, replacement=replacement,
                                         original_spec=str(destination)))


def smoke(pool):
    if read(DSW)["status"] != "PASS":
        raise ValueError("DSW acceptance missing")
    checkpoint = ROOT / "runs/formal-g34/epoch-01"
    return submit_evaluation(pool, f"{PREFIX}-navtest-paired-smoke16",
                             [checkpoint, SMOKE.parent, "--limit", 512, "--shard-size", 2],
                             gpu=16, priority=1, gates=[DSW, checkpoint / "accepted.json"])


def cutover(pool):
    smoke_id = smoke(pool)
    submissions = read(RECEIPT)
    original = ROOT / "records/eval-pipeline-original-submission.json"
    if not original.exists():
        atomic(original, submissions, exclusive=True)
    migrated = []
    for position in range(10):
        for group in ("g34", "g1", "g2", "g5"):
            entry = submissions[group]
            row = entry["evaluation"][position]
            if "paired" in row:
                migrated.append(row)
                continue
            original_pred = row["prediction"]
            original_scores = row["scores"]
            scores = {v: t for v, t in enumerate(original_scores, start=1) if reserve(pool, t)}
            if not scores:
                continue
            replace_prediction = reserve(pool, original_pred)
            if replace_prediction and len(scores) != 2:
                raise RuntimeError(f"Unclaimed prediction with a started scorer for {original_pred}")
            epoch = row["epoch"]
            checkpoint = Path(entry["directory"]) / f"epoch-{epoch:02d}"
            output = ROOT / f"runs/navtest-{group}/epoch-{epoch:02d}"
            args = [checkpoint, output]
            gates = [GATE, DSW, checkpoint / "accepted.json"]
            keep = [task for task in original_scores if task not in scores.values()]
            if replace_prediction:
                gates.append(SMOKE)
            else:
                args.extend(("--score-only", "--source-task", original_pred,
                             "--versions", *scores, "--sibling-tasks", *keep))
            ident = f"{PREFIX}-navtest-{group}-e{epoch:02d}-paired"
            submit_evaluation(pool, ident, args, gpu=16 if replace_prediction else 0,
                              priority=2 if replace_prediction else 1, gates=gates)
            replaced = ([original_pred] if replace_prediction else []) + list(scores.values())
            for previous in replaced:
                archive(pool, previous, ident)
            replacement = dict(epoch=epoch, prediction=ident if replace_prediction else original_pred,
                               scores=[] if replace_prediction else [*keep, ident], paired=ident,
                               supersedes=replaced, cpu_only=not replace_prediction)
            entry["evaluation"][position] = replacement
            atomic(RECEIPT, submissions)
            migrated.append(replacement)
    atomic(GATE, dict(status="PASS", time=stamp(), smoke=smoke_id, migrated=migrated))
    return migrated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "cutover"))
    args = parser.parse_args()
    pool = Pool(FACILITY / "pools/main")
    if args.action == "smoke":
        print(smoke(pool))
    else:
        print(len(cutover(pool)))
