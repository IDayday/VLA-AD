"""Use the complete TUNE cohort to confirm four explicitly frozen readouts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np

from local_controls import NOMINEE, commands, differences
from transfer_local import SOURCE, TASK
from transfer_new import digest, read, unchanged


ROOT = SOURCE / "tune-confirmation"
REGISTER = TASK / "research/edge-local-tune-confirmation.md"
DATA = TASK / "runtime/corpus-raw"
OBS = TASK / "runtime/edge_backbone/sft-g2-formal/TUNE"
PLAN = TASK / "runtime/edge_backbone/sft-g2-formal-priority-plans/TUNE/plan.json"
CACHE = TASK.parents[1] / "Qwen-Drive/1126-batch1-baseline/resources/nav-scoring.json"
ARMS = ("b-nominee", "same-epsilon-ungated", "same-epsilon-hard", "six-components")
COUNT = 17475


def load(name, split="TUNE"):
    return np.load(DATA / split / f"{name}.npy", mmap_mode="r", allow_pickle=False)


def identities():
    top = read(OBS / "complete.json")
    plan = read(PLAN)
    if top["count"] != COUNT or len(set(top["devices"])) != 16 or top["plan_sha256"] != digest(PLAN):
        raise ValueError("The full sixteen-card G2 TUNE archive changed")
    chunks = plan["chunks"]
    tokens, indices = load("token").astype(str), load("index")
    order = {x: i for i, x in enumerate(tokens)}
    if len(order) != COUNT:
        raise ValueError("TUNE canonical scene identity changed")
    coordinates = np.full((COUNT, 2), -1, dtype=np.int32)
    accepted = {x["name"]: x for x in top["chunks"]}
    for j, block in enumerate(chunks):
        path = OBS / block["name"]
        leaf = path / "complete.json"
        if accepted[block["name"]]["sha256"] != digest(leaf):
            raise ValueError("Changed accepted G2 block")
        f = read(leaf)
        count = block["count"]
        if (f["count"], f["plan_sha256"], f["rows_sha256"]) != (count, top["plan_sha256"], block["sha256"]):
            raise ValueError("Changed G2 block membership")
        arrays = [np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in ("token", "index", "z", "query")]
        block_tokens, idx, z, q = arrays
        if z.shape != (count, 132, 2048) or q.shape != (count, 2048) or z.dtype != np.uint16 or q.dtype != np.uint16:
            raise ValueError("A fully shaped G2 causal input was lost")
        row = np.array([order[k] for k in block_tokens.astype(str)])
        if len(set(row)) != count or coordinates[row, 0].max() >= 0 or not np.array_equal(indices[row], idx):
            raise ValueError("The TUNE feature and raw-corpus identities do not align")
        coordinates[row] = np.column_stack((np.full(count, j), np.arange(count)))
    if (coordinates < 0).any():
        raise ValueError("Incomplete TUNE feature membership")
    return chunks, coordinates, tokens, indices


def bind():
    archive = ROOT / "frozen-policy.json"
    if archive.is_file():
        raise FileExistsError("The TUNE control contract is already locked")
    _, _, tokens, _ = identities()
    recordings = load("session").astype(str)
    tune = set(tokens)
    blocks = set(recordings)
    if len(blocks) != 32 or load("aux").shape != (COUNT, 24):
        raise ValueError("Unexpected original recordings or causal state layout")
    train_tokens = load("token", "TRAIN").astype(str)
    train_recordings = dict(zip(train_tokens, load("session", "TRAIN").astype(str), strict=True))
    roles = {}
    for role, count in (("design", 6843), ("confirm", 6895)):
        folder = SOURCE / "evaluations" / role
        path = folder / "tokens.npz"
        if read(folder / "exports.json")["panel"] != digest(path):
            raise ValueError(f"The prior source {role} roster changed")
        with np.load(path, allow_pickle=False) as data:
            other = set(data["tokens"].astype(str))
        source = {train_recordings[k] for k in other}
        if len(other) != count or tune & other or blocks & source:
            raise ValueError(f"The new TUNE overlaps the prior source {role}")
        roles[role] = {"scenes": len(other), "recordings": len(source), "shared_scenes": 0, "shared_recordings": 0}
    test = set(load("token", "TEST").astype(str))
    testing = set(load("session", "TEST").astype(str))
    if len(test) != 12146 or len(testing) != 44 or tune & test or blocks & testing:
        raise ValueError("The TUNE and NAVTEST populations overlap")
    frames = read(CACHE)["TUNE"]
    if len(frames) != COUNT or {r["token"] for r in frames} != tune:
        raise ValueError("The standard score cohort differs from the G2 features")
    native_logs = {r["token"]: r["log_name"] for r in frames}
    if not np.array_equal(load("log").astype(str), np.asarray([native_logs[k] for k in tokens])):
        raise ValueError("TUNE causal inputs and native cache logs differ")
    with ThreadPoolExecutor(12) as pool:
        status = list(pool.map(lambda row: (Path(row["cache_v1"]).is_file(), Path(row["cache_v2"]).is_file()), frames))
    coverage = np.asarray(status).sum(0).tolist()
    if coverage != [COUNT, COUNT]:
        raise ValueError(f"The actual TUNE native cache coverage is {coverage}")
    unchanged(archive, {"status": "FOUR_POST_TEST_READOUTS_FROZEN_BEFORE_TUNE",
              "registration_utc": datetime.now(timezone.utc).isoformat(), "registration": digest(REGISTER),
              "source_nomination": digest(SOURCE / "frozen-policy.json"), "arms": list(ARMS), "rows": COUNT,
              "recordings": len(blocks), "nonoverlap": {**roles, "TEST": {"scenes": len(test),
                   "recordings": len(testing), "shared_scenes": 0, "shared_recordings": 0}},
              "g2_plan": digest(PLAN), "g2_full_acceptance": digest(OBS / "complete.json"),
              "native_cohort": digest(CACHE), "native_cache_available": dict(zip(("v1", "v2"), coverage, strict=True)),
              "aux": digest(DATA / "TUNE/aux.npy"), "historic_exposure": "Used to select earlier models and the upstream G2 checkpoint"})
    print("TUNE frozen", COUNT, len(blocks), coverage, flush=True)


def export():
    import torch
    from dense_eval import Base
    from features import MappedFeatures

    lock = ROOT / "frozen-policy.json"
    bound = read(lock)
    if (bound["source_nomination"] != digest(SOURCE / "frozen-policy.json") or bound["registration"] != digest(REGISTER)
            or bound["g2_full_acceptance"] != digest(OBS / "complete.json") or bound["native_cohort"] != digest(CACHE)
            or bound["aux"] != digest(DATA / "TUNE/aux.npy") or bound["arms"] != list(ARMS)):
        raise ValueError("The pre-outcome TUNE lock changed")
    chunks, positions, tokens, indices = identities()
    features = MappedFeatures(OBS, chunks, positions, tokens, indices, bound["g2_plan"])
    aux = load("aux")
    model = Base()
    torch.set_num_threads(6)
    rows = {k: [] for k in ARMS}
    gate = []
    with torch.inference_mode():
        for i in range(0, COUNT, 48):
            selected = np.arange(i, min(i+48, COUNT))
            data = features.gather(selected)
            p, _, prior, _ = model(data["z"], data["query"], torch.from_numpy(np.array(aux[selected], copy=True)))
            poses, scores = p.numpy(), prior.numpy()
            tracks, behavior_gate, _, _, winner = commands(poses, scores)
            per_arm = {"b-nominee": tracks[NOMINEE], "six-components": poses[np.arange(len(poses)), winner],
                       **{key: tracks[key] for key in ARMS if key.startswith("same-epsilon-")}}
            for key in ARMS:
                rows[key].append(per_arm[key])
            gate.append(behavior_gate)
    dest = ROOT / "official/TUNE"
    files = {}
    total = {key: np.concatenate(values) for key, values in rows.items()}
    for key, v in total.items():
        if v.shape != (COUNT, 8, 3) or not np.isfinite(v).all():
            raise ValueError("A TUNE policy emitted invalid commands")
        f = dest / (key + ".json")
        unchanged(f, dict(zip(tokens.tolist(), v.tolist(), strict=True)))
        files[key] = digest(f)
    unchanged(dest / "exports.json", {"files": files, "aliases": {key: key for key in ARMS},
                                       "rows": COUNT, "bound": digest(lock)})
    unchanged(dest / "geometry.json", {"rows": COUNT, "behavior_gate": int(np.concatenate(gate).sum()),
                 "changes_from_nominee": {key: differences(total["b-nominee"], total[key]) for key in ARMS[1:]},
                 "exports": digest(dest / "exports.json")})
    print("TUNE identical forecasts ready for both protocols", COUNT, flush=True)


def score(protocol):
    import official
    official.ROOT = ROOT
    launch = subprocess.run

    def bounded(argv, **kw):
        argv = list(argv)
        if "--workers" in argv:
            i = argv.index("--workers") + 1
            argv[i] = str(min(int(argv[i]), 24))
        return launch(argv, **kw)

    with patch.object(subprocess, "run", bounded):
        official.score("TUNE", protocol)


def pair():
    import pandas as pd

    dest = ROOT / "official/TUNE"
    lock = ROOT / "frozen-policy.json"
    x = dest / "exports.json"
    ex = read(x)
    tokens = load("token").astype(str)
    canonical = np.argsort(tokens)
    groups, ix, size = np.unique(load("session").astype(str)[canonical], return_inverse=True, return_counts=True)
    rng = np.random.default_rng(271106)
    samples = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=10000)
    denominator = samples @ size
    results = {}
    if ex["bound"] != digest(lock) or ex["rows"] != COUNT or (len(tokens), len(groups)) != (COUNT, 32):
        raise ValueError("TUNE export lock or population changed")
    for protocol in ("v1", "v2"):
        native = dest / f"native-{protocol}"
        proof = read(native / "complete.json")
        verified = read(dest / f"{protocol}-verified.json")
        if (verified["export_sha256"] != digest(x) or verified["native_sha256"] != digest(native / "complete.json")
                or {arm: v["sha256"] for arm, v in proof["predictions"].items()} != ex["files"]
                or not proof["full_split_covered"] or proof["scenes"] != COUNT):
            raise ValueError("TUNE protocols did not verify the common predictions")
        values, comfort = {}, {}
        for arm in ARMS:
            ac = proof["models"][arm]
            path = native / arm / "per-scene.csv.gz"
            if digest(path) != ac["files_sha256"][path.name]:
                raise ValueError("Changed verified TUNE raw score rows")
            data = pd.read_csv(path, dtype={"token": str}).sort_values("token")
            value = 100 * data["score"].to_numpy()
            if (not np.array_equal(data["token"], tokens[canonical]) or
                    not np.isclose(value.mean(), ac["value"], atol=1.e-8, rtol=0)):
                raise ValueError("Different TUNE raw-to-native aggregate")
            if protocol == "v2":
                comfort[arm] = int(data["two_frame_extended_comfort"].notna().sum())
                if comfort[arm] != int(ac["metric_counts"]["two_frame_extended_comfort"]):
                    raise ValueError("The reported TUNE extended-comfort population changed")
            values[arm] = value
        differences_ = {}
        for a in ARMS[:2]:
            for b in ARMS:
                if a == b:
                    continue
                delta = values[a] - values[b]
                stat = np.bincount(ix, weights=delta)
                differences_[a + " minus " + b] = {"diff": float(delta.mean()),
                    "ci95": np.quantile(samples @ stat / denominator, [0.025, 0.975]).tolist()}
        results[protocol] = {"native": digest(native / "complete.json"), "scores": {k: float(v.mean()) for k, v in values.items()},
                             "ec_valid": comfort, "paired": differences_}
    unchanged(dest / "paired.json", {"status": "TUNE_EXISTING_SPLIT_FOUR_FIXED_READOUTS_ACCEPTED", "rows": COUNT,
              "recordings": len(groups), "freeze": digest(lock), "common_forecasts": digest(x), "results": results})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("bind", "export", "score", "pair"))
    p.add_argument("--protocol", choices=("v1", "v2"))
    a = p.parse_args()
    if a.action == "score":
        score(a.protocol)
    else:
        {"bind": bind, "export": export, "pair": pair}[a.action]()
