"""Evaluate seeds in order and run NAVHARD for the first qualifying seed."""
import csv
import math
from pathlib import Path
from statistics import fmean
import subprocess
from time import monotonic, sleep

from poollib.common import Pool, atomic, read, sha
from poollib.monitor import snapshot
from poollib.queue import submit

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT / "records"
PRIOR = ROOT.parent / "e07-three-seeds/records"
STAGE = ROOT.parents[1]
CHECKPOINT_RECEIPT = STAGE / "extension/formal/train/epoch-07.json"
SELECTION = STAGE.parent.parent / "1127-batch4-edge-navsim-posttraining/selection"
POOL = Pool(Path("/mnt/workspace/compute-pool/pools/main"))
GROUP = "edge1210-s7-e07-seed-search"
FIRST_SEED = 20261126
MINIMUM = 87.0


def wait_for_smoke(kind, seed):
    path = RECORDS / f"dsw-{kind}-s{seed}.json"
    deadline = monotonic() + 300
    while not path.is_file():
        if monotonic() > deadline:
            raise TimeoutError(f"Still waiting for DSW receipt {path}")
        sleep(4)
    row = read(path)
    assert (row["status"], row["epoch"], row["seed"], row["checkpoint"]) == (
        "PASS", 7, seed, read(CHECKPOINT_RECEIPT)["checkpoint"])
    assert row["coverage"] == (3 if kind == "navtest" else 12)
    return path


def queue(kind, seed, smoke):
    name = f"{kind}-s{seed}"
    ident = f"{GROUP}-{name}"
    path = POOL.path / "tasks" / f"{ident}.json"
    if not path.exists():
        prior = read(PRIOR / f"queue-edge1210-s7-e07-three-seeds-{kind}-s20261124.json")
        files = {p: d for p, d in prior["code_files"].items() if not p.endswith("/entry.sh")}
        assert all(sha(POOL.resolve(p)) == d for p, d in files.items())
        submit(POOL, ["/bin/bash", str(ROOT / "entry.sh"), "run", kind, str(seed)],
               ident=ident, group=GROUP, priority=100, cwd=ROOT, exclusive=True,
               labels=prior["labels"], required_paths=prior["required_paths"], **prior["resources"],
               requires_status=[dict(path=POOL.portable(p), status="PASS")
                                for p in (CHECKPOINT_RECEIPT, smoke)],
               code_files=[ROOT / "seed_job.py", *files], timeout_seconds=5400)
    row = read(path)
    assert row["priority"] == 100 and row["group"] == GROUP
    atomic(RECORDS / f"queue-{name}.json", row)
    return ident


def wait_for_job(ident):
    prior = None
    while True:
        result = snapshot(POOL, GROUP, heartbeat_seconds=180)
        tasks = result["tasks"]
        row = next(t for t in tasks if t["id"] == ident)
        nodes = {row.get("node")} if row["status"] == "RUNNING" else set()
        alerts = [alert for alert in result["alerts"] if alert["subject"] in nodes | {ident}]
        atomic(RECORDS / "live.json", dict(time=result["time"], tasks=tasks, alerts=alerts))
        current = (row["status"], row.get("node"))
        if current != prior:
            print(ident, *current, flush=True)
            prior = current
        if alerts:
            raise RuntimeError(f"Pool requires attention for {ident}: {alerts}")
        if row["status"] == "COMPLETE":
            return
        sleep(35)


def run(kind, seed, smoke, coverage):
    ident = queue(kind, seed, smoke)
    wait_for_job(ident)
    path = RECORDS / f"{kind}-s{seed}.json"
    row = read(path)
    assert (row["status"], row["epoch"], row["seed"], row["checkpoint"], row["coverage"]) == (
        "PASS", 7, seed, read(CHECKPOINT_RECEIPT)["checkpoint"], coverage)
    return row, path


def verify_navtest(row):
    reference = read(PRIOR / "accepted.json")
    scored = read(row["acceptance"])
    assert scored["identity"]["observation_sha"] == reference["navtest_observation_sha"]
    assert (scored["gpu_processes_per_card"], scored["cpu_scorers_total"]) == (4, 32)
    expected = {case[0] for case in read(SELECTION / "index/TEST.json")}
    assert len(expected) == 12146
    for version, key in (("v1", "pdms"), ("v2", "epdms")):
        with (Path(row["output"]) / version / "scene-scores.csv").open() as stream:
            cases = list(csv.DictReader(stream))
        assert len(cases) == len(expected) and {case["token"] for case in cases} == expected
        measured = 100 * fmean(float(case["score"]) for case in cases)
        assert math.isclose(measured, row[key], abs_tol=1e-9) and scored[version]["value"] == row[key]


def main():
    smoke = wait_for_smoke("navtest", FIRST_SEED)
    trials = []
    seed = FIRST_SEED
    while True:
        scores, path = run("navtest", seed, smoke, 12146)
        verify_navtest(scores)
        qualifies = min(scores["pdms"], scores["epdms"]) >= MINIMUM
        trials.append(dict(seed=seed, pdms=scores["pdms"], epdms=scores["epdms"],
                           qualifies=qualifies, navtest_receipt=str(path)))
        atomic(RECORDS / "trials.json", dict(threshold=MINIMUM, trials=trials))
        print("NAVTEST", trials[-1], flush=True)
        if qualifies:
            break
        seed += 1

    hard_smoke = RECORDS / f"dsw-navhard-s{seed}.json"
    if not hard_smoke.exists():
        with (ROOT / "dsw" / f"navhard-s{seed}.log").open("a") as stream:
            subprocess.run(["/bin/bash", str(ROOT / "entry.sh"), "smoke", "navhard", str(seed)],
                           check=True, stdout=stream, stderr=subprocess.STDOUT)
    hard, hard_path = run("navhard", seed, wait_for_smoke("navhard", seed), 5912)
    raw = Path(hard["output"]) / "v2"
    official = read(raw / "accepted.json")
    assert hard["pairs"] == 225 and (raw / "official-pair-scores.pkl").is_file()
    assert all(official[key] == hard[key] for key in ("coverage", "pairs", "seed", "value", "stage1", "stage2"))
    result = dict(status="PASS", epoch=7, seed=seed, checkpoint=scores["checkpoint"],
                  threshold=MINIMUM, trials=trials, pdms=scores["pdms"], epdms=scores["epdms"],
                  navhard=hard["value"], navhard_stage1=hard["stage1"], navhard_stage2=hard["stage2"],
                  navtest_coverage=12146, navhard_coverage=5912, navhard_pairs=225,
                  navhard_receipt=str(hard_path))
    atomic(RECORDS / "accepted.json", result)
    print("PASS", result, flush=True)


if __name__ == "__main__":
    main()
