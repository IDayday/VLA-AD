"""Register the split-isolated scientific decision before starting the full scoring run."""
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

from checkpoint import TASK, checked, read, save, digest, verify

VERSION = "v008-original-residual"
STAGES = ("train", "tune", "test")
SEEDS = [20261121, 20261122, 20261123]

def collection(log):
    return log.rsplit("_", 2)[0]

def population():
    base = TASK.parent / "1121-first-baselines/work/navsim/formal"
    groups, counts = {}, {}
    for stage in STAGES:
        logs, tokens = set(), set()
        for path in sorted(base.glob(f"*-edge-single-{stage}-*/plan.json")):
            cases = read(path)["cases"]
            logs.update(collection(c["log_name"]) for c in cases)
            new_tokens = {c["token"] for c in cases}
            assert len(new_tokens) == len(cases) and not tokens.intersection(new_tokens)
            tokens.update(new_tokens)
        groups[stage], counts[stage] = logs, len(tokens)
    assert [counts[k] for k in STAGES] == [85813, 17475, 12146]
    assert sum(map(len, groups.values())) == len(set.union(*groups.values()))
    return groups, counts

def main():
    archive = checked(VERSION)
    verify(VERSION)
    folder = TASK / "records" / VERSION
    rec = folder / "fulltest"
    rec.mkdir(exist_ok=True)
    reference = TASK / "records/v007-wide-residual/transfer/ACCEPTED.json"
    source = archive / "training"
    split = read(source / "split.json")
    train_parts = [set(split[part]["sessions"]) for part in ("train", "validation", "confirm")]
    groups, counts = population()
    assert set.union(*train_parts) == groups["train"]
    assert [len(s) for s in train_parts] == [112,8,10]
    assert len(set.union(*train_parts)) == sum(map(len,train_parts))
    sha = digest(archive / "CHECKPOINT.json")
    direct = read(folder / "direct/dsw-measured.json")
    assert direct["status"] == "accepted" and direct["archive"] == sha and direct["seeds"] == SEEDS
    tune = read(reference)["results"]["original"]
    confirms = {}
    for version in (1,2):
        p = folder / f"confirm768/v{version}.json"
        row = read(p)
        assert row["sha256"] == sha and row["status"] == "accepted" and row["seeds"] == SEEDS
        assert row["endpoints"] == 768 and row["sessions"] == 10
        row_tune = tune[str(version)]
        if (row_tune["new"] <= 85 or row["score"] < 84 or row["session_delta_ci"][0] <= 0):
            raise ValueError(f"Development evidence did not pass selection for v{version}: {row}")
        confirms[str(version)] = dict(score=row["score"], delta=row["delta"], source_sha256=digest(p))
    freeze = rec / "FREEZE.json"
    if freeze.exists():
        assert read(freeze)["archive_sha256"] == sha
    else:
        assert not (rec / "v1.json").exists() and not (rec / "v2.json").exists()
        save(freeze, dict(utc=datetime.now(timezone.utc).isoformat(), policy=VERSION, archive_sha256=sha,
              head_sha256=digest(archive/"policy/head.npz"), train_partitions=digest(source/"split.json"),
              population={k:dict(sessions=len(groups[k]),tokens=counts[k]) for k in STAGES}, training_confirm=confirms,
              tune_source_sha256=digest(reference), tune96={k:tune[k]["new"] for k in tune}, direct_dsw_sha256=digest(folder/"direct/dsw-measured.json"),
              selection_rule="Both TUNE96 means >85, both independent confirm768 means >=84 and paired session improvement CI lower bounds >0.",
              test_protocol="All 12146 standard NAVTEST tokens, one cached original Edge sample per fixed seed and one frozen residual; no reselection. Official v1.1 and single-stage v2.2; all next/previous comfort across full population.",
              seeds=SEEDS, success="both full-seed mean scores >85/100 and DLC end-to-end parity accepted"))
        freeze.chmod(0o444)
    for proc in ("replay_cohort.py","submit_replay_r2.py"):
        subprocess.run([sys.executable,"-B",TASK/"code"/proc,"fulltest"],check=True)

if __name__ == "__main__":
    main()
