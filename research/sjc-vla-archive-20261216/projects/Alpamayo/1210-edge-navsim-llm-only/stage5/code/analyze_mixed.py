"""Pair the two frozen nCoC epoch-4 runs and audit turn continuity at the label boundary."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

from screen import BATCH4, BINDING, NAV_INDEX, SIM_ROOT, STAGE, digest, frames_at, linked, read

sys.path.insert(0, str(BATCH4 / "code"))
from prepare import global_planar, local_poses


TASK = STAGE.parent
MIXED = STAGE / "runs/40-40-20-b384-m2-e05"
SEED = 20261121
DAC = "drivable_area_compliance"


def predictions(root, tokens):
    plans = {}
    for shard in sorted((root / "pred").glob("*.npz")):
        with np.load(shard) as block:
            if int(block["seed"]) != SEED:
                raise ValueError(shard)
            for token, plan in zip(block["token"], block["plan"], strict=True):
                if token in plans:
                    raise ValueError(token)
                plans[token] = plan
    if set(plans) != set(tokens):
        raise ValueError(root)
    return np.stack([plans[t] for t in tokens])


def test_poses():
    binding = read(BINDING)
    groups = defaultdict(list)
    for index in binding["indices"]["TEST"]:
        row = binding["rows"][index]
        groups[row["raw_path"]].append((row["token"], row["frame_index"]))
    rows = {}
    for path, cases in groups.items():
        frames = frames_at(path)
        for token, i in cases:
            clip = frames[i-3:i+9]
            if clip[3]["token"] != token or len(clip) != 12:
                raise ValueError(token)
            poses = np.array([global_planar(f) for f in clip])
            continuous = all(linked(x, y) for x, y in zip(clip, clip[1:]))
            rows[token] = (local_poses(poses, poses[3]), continuous)
    tokens = sorted(rows)
    poses, continuous = zip(*(rows[t] for t in tokens))
    return tokens, np.stack(poses), np.array(continuous)


def test_scores(root, version, tokens, plans, truth, continuous):
    accepted = read(root / "accepted.json")
    metrics = accepted[version]
    folder = root / version
    scores = pd.read_csv(folder / "scene-scores.csv", dtype={"token": str}).set_index("token")
    blocks = pd.concat(pd.read_pickle(p) for p in sorted(folder.glob("*.pkl")))
    raw = blocks.set_index("token")
    if (metrics["seed"] != SEED or not raw.seed.eq(SEED).all()
            or not scores.index.is_unique or not raw.index.is_unique
            or sorted(raw.index) != tokens or sorted(scores.index) != tokens
            or not np.isclose(scores.score.mean() * 100, metrics["value"])):
        raise ValueError(folder)
    result = scores.join(raw[[DAC]]).loc[tokens]
    # Project the endpoint difference onto the recorded car's lateral axis at 4 s.
    x, y, yaw = truth[continuous, -1].T
    dx, dy = plans[continuous, -1, :2].T - np.stack([x, y])
    lateral = np.abs(dy * np.cos(yaw) - dx * np.sin(yaw))
    stats = dict(score=metrics["value"], zero=int(result.score.eq(0).sum()),
                 offroad=int(result[DAC].eq(0).sum()), lateral_error_m=float(lateral.mean()),
                 lateral_over_2m=int((lateral > 2).sum()))
    return result, stats


def navtest():
    tokens, truth, continuous = test_poses()
    roots = [TASK / "runs/navtest/epoch-04", MIXED / "navtest/epoch-04"]
    identities = [read(root / "identity.json") for root in roots]
    if len(tokens) != 12146 or len({r["observation_sha"] for r in identities}) != 1:
        raise ValueError("Different NAVTEST cohorts")
    plans = [predictions(root, tokens) for root in roots]
    # Use the model's nominal 0.5 s history interval throughout the speed split.
    speed = 2 * np.linalg.norm(truth[:, 2, :2], axis=1)
    result = dict(coverage=len(tokens), continuous=int(continuous.sum()), identities=identities)
    result["turns"] = {
        name: turn_stats(truth[continuous, :4], plan[continuous, 0, 2])
        for name, plan in zip(("baseline", "mixed"), plans, strict=True)
    }
    for version in ("v1", "v2"):
        (old, baseline), (new, mixed) = [
            test_scores(root, version, tokens, plan, truth, continuous)
            for root, plan in zip(roots, plans, strict=True)
        ]
        delta = (new.score - old.score) * 100
        lost = (old.score > 0) & (new.score == 0)
        recovered = (old.score == 0) & (new.score > 0)
        both = (old.score > 0) & (new.score > 0)
        bands = {}
        for low, high in [(-1, 2), (2, 5), (5, 10), (10, np.inf)]:
            mask = (speed > low) & (speed <= high)
            bands[f"({low},{high}]"] = dict(count=int(mask.sum()), delta=float(delta[mask].mean()),
                                             points=float(delta[mask].sum() / len(tokens)))
        result[version] = dict(baseline=baseline, mixed=mixed, delta=float(delta.mean()),
                               new_zeros=int(lost.sum()), recovered=int(recovered.sum()),
                               new_zeros_offroad=int((lost & new[DAC].eq(0)).sum()),
                               both_positive_points=float(delta[both].sum() / len(tokens)),
                               sessions_down=int((delta.groupby(old.session).mean() < 0).sum()),
                               sessions=int(old.session.nunique()), speed_mps=bands)
    return result


def turn_stats(history, next_yaw):
    speed = 2 * np.linalg.norm(history[:, -2, :2], axis=1)
    previous = np.rad2deg(-history[:, -2, 2])
    following = np.rad2deg(next_yaw)
    turning = (speed > 2) & (speed <= 10) & (abs(previous) >= 2) & (abs(previous) <= 10)
    jump = np.abs(following - previous) > 3
    aligned = following[turning] * np.sign(previous[turning])
    return dict(count=len(history), above_5_mps_pct=float((speed > 5).mean() * 100),
                jump_pct=float(jump.mean() * 100), turning=int(turning.sum()),
                history_deg=float(np.abs(previous[turning]).mean()), following_deg=float(aligned.mean()),
                turn_jump_pct=float(jump[turning].mean() * 100))


def simulated_poses(row):
    _, partition, token, log, _, _ = row
    frames = frames_at(SIM_ROOT / "navsim_logs" / partition / log)
    if frames[3]["log_token"] != token:
        raise ValueError(log)
    poses = np.array([global_planar(f) for f in frames[:5]])
    return local_poses(poses, poses[3])


def training_labels():
    roster = MIXED / "roster.json"
    if digest(roster) != read(MIXED / "roster-accepted.json")["roster_sha256"]:
        raise ValueError(roster)
    rows = read(roster)
    groups = defaultdict(list)
    for row in rows:
        if row[0] == "navsim6":
            groups[row[3]].append(row[4])
    real = []
    for log, indices in groups.items():
        history = frames_at(NAV_INDEX / f"{log}.inputs.pkl")[2]
        targets = frames_at(NAV_INDEX / f"{log}.targets.pkl")
        real.extend(np.vstack([history[i][0], targets[i][1][1]]) for i in indices)
    poses = np.stack(real)
    result = {"navsim6": turn_stats(poses[:, :4], poses[:, 4, 2])}
    rng = np.random.default_rng(SEED)
    for family in ("pdm", "recovery"):
        pool = [r for r in rows if f"_{family}_" in r[1]]
        sample = [pool[i] for i in rng.choice(len(pool), 4096, replace=False)]
        with ThreadPoolExecutor(max_workers=4) as workers:
            poses = np.stack(list(workers.map(simulated_poses, sample)))
        result[family] = turn_stats(poses[:, :4], poses[:, 4, 2])
    return result


def navhard():
    cases = read(BATCH4 / "selection/early_test/index/navhard-cases.json")
    groups = defaultdict(list)
    for case in cases:
        if case["synthetic"]:
            groups[case["raw_path"]].append(case)
    histories = {}
    for path, group in groups.items():
        frames = frames_at(path)
        positions = {frame["token"]: i for i, frame in enumerate(frames)}
        for case in group:
            token = case["token"]
            i = positions[token]
            clip = frames[i-3:i+1]
            if [f["token"] for f in clip] != case["history_frame_tokens"]:
                raise ValueError(token)
            poses = np.array([global_planar(f) for f in clip])
            histories[token] = local_poses(poses, poses[-1])
    tokens = sorted(row["token"] for row in cases)
    synthetic = [t in histories for t in tokens]
    history = np.stack([histories[t] for t in tokens if t in histories])
    result = {}
    for tag, source in [("baseline", TASK / f"stage4/records/navhard-plain-{SEED}.json"),
                        ("mixed", MIXED / f"navhard-epoch-04-{SEED}.json")]:
        row = read(source)
        if (row["status"], row["epoch"], row["coverage"], row["pairs"], row["seed"]) != ("PASS", 4, 5912, 225, SEED):
            raise ValueError(source)
        plans = predictions(Path(row["output"]), tokens)
        result[tag] = dict(score=row["value"], stage1=row["stage1"], stage2=row["stage2"],
                           dac=row["metric_values"][DAC], checkpoint=row["checkpoint"],
                           stage2_unweighted=turn_stats(history, plans[synthetic, 0, 2]))
    return result


if __name__ == "__main__":
    receipt = dict(seed=SEED, epoch=4, navtest=navtest(), navhard=navhard(), labels=training_labels())
    for tag, identity in zip(("baseline", "mixed"), receipt["navtest"]["identities"], strict=True):
        if (identity["epoch"], identity["seed"], identity["checkpoint"]) != (4, SEED, receipt["navhard"][tag]["checkpoint"]):
            raise ValueError(identity)
    output = STAGE / "records/mixed-vs-original.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt, allow_nan=False, indent=2) + "\n")
    temporary.replace(output)
