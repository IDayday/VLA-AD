"""Recheck split isolation, candidate IDs and hashes before reading any teacher labels."""
import sys
from pathlib import Path
from collections import Counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT.parent
PREVIOUS = TASK / "stage5"
RECOG = TASK.parents[1] / "ReCogDrive"
SCORING = RECOG / "1021-simscale_rl_baseline"
sys.path.insert(0, str(PREVIOUS / "code"))
from screen import BATCH4, BINDING, NAV_INDEX, SIM_ROOT, digest, read, write, frames_at, retry, linked
from compose import training_sources

sys.path.insert(0, str(BATCH4 / "code"))
from prepare import global_planar, local_poses

HARD_INDEX = BATCH4 / "selection/early_test/index"
CANDIDATES = ROOT / "data/pdm-candidates.json"
SEED = 42


def check_sources():
    groups, hashes = training_sources(PREVIOUS / "data")
    binding = read(BINDING)
    assert digest(BINDING) == read(PREVIOUS / "data/navsim-summary.json")["bound_sha256"]
    parents = {row["token"]: row for row in binding["rows"]}
    real = groups["TRAIN-6p4s"] + groups["TUNE-6p4s"] + groups["TRAIN-4s"] + groups["TUNE-4s"]
    candidates = groups["pdm"]
    assert len(real) == 102328 and len(candidates) == 237372
    test = [binding["rows"][i] for i in binding["indices"]["TEST"]]
    hard = read(HARD_INDEX / "navhard-cases.json")
    splits = {}
    for label, rows in (("NAVTEST", test), ("NAVHARD", hard)):
        logs = {row["log_name"] for row in rows}
        if label == "NAVTEST":
            logs.update(p.stem for p in Path(test[0]["raw_path"]).parent.glob("*.pkl"))
        sessions = {log.rsplit("_", 2)[0] for log in logs}
        splits[label] = (logs, sessions)
    result = {}
    for name, rows in (("real", real), ("pdm", candidates)):
        tokens = set()
        logs = set()
        sessions = set()
        for row in rows:
            if name == "pdm":
                kind, part, child, filename, log, end = row
                token, variant = child.split("-")
                assert kind == "simscale4" and part == f"synthetic_reaction_pdm_v1.0-{int(variant)}"
                assert filename == f"{log}-{child}.pkl" and end == 11
            else:
                token = row[2]
                log = row[3] if row[0] == "navsim6" else Path(row[3]).stem
            parent = parents[token]
            assert log == parent["log_name"] and parent["session"] == log.rsplit("_", 2)[0]
            tokens.add(token)
            logs.add(log)
            sessions.add(parent["session"])
        overlap = {k: dict(logs=len(logs & v[0]), sessions=len(sessions & v[1])) for k,v in splits.items()}
        if any(sum(pair.values()) for pair in overlap.values()):
            raise ValueError((name, overlap))
        result[name] = dict(rows=len(rows), parents=len(tokens), logs=len(logs), sessions=len(sessions), overlap=overlap)
    write(CANDIDATES, candidates)
    write(ROOT / "data/navsim.json", real)
    receipt = dict(status="PASS", inputs=hashes, sources=result, by_partition=Counter(r[1] for r in candidates),
                   candidate_sha256=digest(CANDIDATES), navsim_sha256=digest(ROOT / "data/navsim.json"),
                   held={k:dict(logs=len(v[0]),sessions=len(v[1])) for k,v in splits.items()})
    write(ROOT / "records/sources.json", receipt)
    print(receipt)


def load_candidates():
    if read(ROOT / "records/sources.json")["candidate_sha256"] != digest(CANDIDATES):
        raise ValueError("Candidate roster mismatch")
    return read(CANDIDATES)


def trace_features(poses):
    """Four history frames, then eight future poses in the current ego frame at 2 Hz."""
    delta = np.diff(poses[:, :2], axis=0)
    v = np.linalg.norm(delta, axis=1) * 2
    turns = np.diff(np.unwrap(poses[:, 2])) * (180 / np.pi)
    accel = 2 * np.diff(v)
    return dict(speed=v[2], history_turn=turns[2], first_turn=turns[3], jump=abs(turns[3]-turns[2]),
                turn=abs(poses[-1,2])*180/np.pi, max_turn=max(abs(turns[3:])),
                accel=max(abs(accel[2:])), jerk=max(abs(np.diff(accel[2:])))*2,
                lat_acc=max(v[3:] * np.abs(np.deg2rad(turns[3:]))*2),
                peak_speed=max(v[3:]), min_speed=min(v[3:]), speed_drop=v[2]-min(v[3:]),
                end_speed=v[-1], length=v[3:].sum()/2, end_y=poses[-1,1], end_x=poses[-1,0],
                end_yaw=np.rad2deg(poses[-1,2]), y1=poses[5,1], y2=poses[7,1],
                swing=abs(turns[3:]).sum()-abs(turns[3:].sum()))


if __name__ == "__main__":
    check_sources()
