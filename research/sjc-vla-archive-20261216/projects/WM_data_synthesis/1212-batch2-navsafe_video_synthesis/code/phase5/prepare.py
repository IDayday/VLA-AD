"""Assemble the E4 native input contract from the approved phase-4 cohort."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import pickle
import random

import numpy as np
from common import TASK, LEGACY, BASE, WORK, REC, digest, read, write

QUOTAS = {"restart": 300, "turn": 1500, "slow": 600, "steady": 400, "wait": 200}
SOURCES = {"edge_edit", "new_edit", "prior_edit", "real", "relabel"}
INDEX = WORK / "index"


def pkl(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def classify(rows, log):
    targets = pkl(LEGACY / f"{log}.targets.pkl")
    found = defaultdict(list)
    for row in rows:
        time, xyh = targets[row[2]]
        poses = np.stack([np.interp(np.arange(65) / 10, time / 1e6, v) for v in xyh.T], axis=1)
        speed = np.linalg.norm(poses[5:, :2] - poses[:-5, :2], axis=1) * 2
        initial, final = speed[[0, -1]]
        angle = np.abs(np.rad2deg(poses[:, 2]))
        if speed.min() < 1 and final > 2:
            group = "restart"
        elif angle.max() >= 17 and final > 1:
            group = "turn"
        elif initial > 3 and final >= .5 and initial - final >= 1.5:
            group = "slow"
        elif angle[-1] <= 10 and speed.min() > 3 and np.ptp(speed) < 2:
            group = "steady"
        elif final < .5:
            group = "wait"
        else:
            continue
        found[group].append((row, group == "turn" and angle[-1] > 30,
                             int(np.sign(poses[np.argmax(angle), 2])), min(int(initial / 3), 5)))
    return found


def replay(sessions):
    groups = defaultdict(list)
    for row in read(LEGACY / "TRAIN.json"):
        if row[1].rsplit("_", 2)[0] not in sessions:
            groups[row[1]].append(row)
    buckets = defaultdict(list)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for found in pool.map(classify, groups.values(), groups):
            for group, entries in found.items():
                buckets[group].extend(entries)
    epochs = [[] for _ in range(4)]
    rng = random.Random(42)
    for group, count in QUOTAS.items():
        entries = buckets[group]
        assert len(entries) >= 4 * count, (group, len(entries))
        strata = defaultdict(list)
        for item in entries:
            _, strong, direction, speed = item
            strata[strong, direction, speed].append(item)
        # Interleave logs within a behavior stratum, and distribute each stratum across epochs.
        order = []
        for key in sorted(strata, reverse=True):
            by_log = defaultdict(list)
            for item in strata[key]:
                by_log[item[0][1]].append(item)
            queues = list(by_log.values())
            for q in queues:
                rng.shuffle(q)
            rng.shuffle(queues)
            for i in range(max(map(len, queues))):
                order.extend(q[i][0] for q in queues if i < len(q))
        for i, epoch in enumerate(epochs):
            epoch.extend(dict(row=r, source="replay", category=group, sample_id=r[0])
                         for r in order[i:count * 4:4])
    return epochs, {k: len(v) for k, v in buckets.items()}, sum(map(len, groups.values()))


def binds(index, logs):
    INDEX.mkdir(parents=True, exist_ok=True)
    for log in logs:
        for suffix in ("inputs", "targets"):
            name = f"{log}.{suffix}.pkl"
            source = (index / name).resolve(strict=True)
            dest = INDEX / name
            if not dest.is_symlink():
                dest.symlink_to(source)
            assert dest.resolve(strict=True) == source


def main():
    rec = TASK / "records/phase4"
    verified = read(rec / "verified.json")
    for name, sha in verified["sha256"].items():
        assert digest(rec / name) == sha
    selected = set(read(rec / "retain.json"))
    root = TASK / read(rec / "freeze.json")["source"] / "quality"
    release = TASK / "work/phase3/release"
    data = {}
    with (release / "combined.jsonl").open() as stream:
        for row in map(json.loads, stream):
            if row["sample_id"] in selected or row["stage3_source"] in {"real", "relabel"}:
                data[row["sample_id"]] = row
    assert len(data) == 8990 and len(selected) == 1927
    items = []

    def collect(index, accepted, wm):
        rows = read(index / "TRAIN.json")
        assert [r[1] for r in rows] == accepted
        used = set()
        for r in read(index / "manifest.json"):
            key = r["sample_id"]
            if key not in data or (key in selected) != wm:
                continue
            row = data[key]
            assert r["row"][0] == row["token"] and r["category"] == row["event"]["kind"]
            if wm:
                assert any(v["model_generated"] for v in r["views"].values())
            used.add(r["row"][1])
            items.append(dict(row=r["row"], source="wm" if wm else row["stage3_source"],
                              category=r["category"], sample_id=key))
        binds(index, used)

    for shard in ("shard-00", "shard-01"):
        path = root / shard
        receipt = read(path / "loader.json")
        assert receipt["status"] == "PASS"
        collect(path / "train/index", receipt["ids"], True)
    real = release / "real-index"
    assert read(real / "assembly.json")["status"] == "PASS"
    collect(real, [r[1] for r in read(real / "TRAIN.json")], False)
    counts = Counter(r["source"] for r in items)
    assert counts == {"wm": 1927, "real": 6201, "relabel": 862}
    tokens = {r["row"][0] for r in items}
    assert len(tokens) == 8990
    forbid = read(TASK / "records/source-inventory.json")["forbidden_sessions"]
    sessions = {r["session"] for r in data.values()}
    assert not sessions.intersection(forbid["NAVSAFE"])
    replays, capacity, pool_count = replay(sessions | set(forbid["NAVSAFE"]))
    replay_tokens = {r["row"][0] for epoch in replays for r in epoch}
    assert len(replay_tokens) == 12000 and not tokens.intersection(replay_tokens)
    binds(LEGACY, {r["row"][1] for epoch in replays for r in epoch})
    files = {}
    for e, extra in enumerate(replays, 1):
        epoch = items + extra
        random.Random(42 + e).shuffle(epoch)
        path = INDEX / f"epoch-{e}.json"
        write(path, epoch)
        files[path.name] = digest(path)
    # A 22-sample tail for the same DDP loss-normalization path as formal training.
    smoke = [next(r for r in items+replays[0] if r["source"] == source)
             for source in ("wm", "real", "relabel", "replay")]
    used = {r["sample_id"] for r in smoke}
    smoke.extend([r for r in epoch if r["sample_id"] not in used][:18])
    write(INDEX / "smoke.json", smoke)
    files["smoke.json"] = digest(INDEX / "smoke.json")
    proof = dict(status="PASS", source_counts=counts, replay_capacity=capacity, replay_pool=pool_count,
                 epochs=files, total_per_epoch=11990, unique=20990,
                 base={name: digest(BASE / name) for name in
                       ("model.safetensors", "config.json", "tokenizer.json")})
    write(REC / "data.json", proof)
    print(proof)


if __name__ == "__main__":
    main()
