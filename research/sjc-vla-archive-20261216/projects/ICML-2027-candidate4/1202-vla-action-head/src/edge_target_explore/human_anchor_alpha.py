"""Measure two fixed intermediate pullbacks with the exact shared six-head forward."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from anchor_explore import TASK, digest, read, unchanged
from bc_expand import bind
from navhard_a_search import inputs
from navhard_selector_fit import intervals

PACKAGE = TASK / "delivery/edge-g2-ab-human"
sys.path.insert(0, str(PACKAGE))
from run_shared import Readout, SharedForward

HOME = TASK / "runtime/edge-target-explore/human-anchor-alpha"
LOCK = HOME / "frozen.json"
PLAN = TASK / "research/edge-human-six-alpha-response.md"
RULES = {
    "six-hard-mean": 0.,
    "human-six-joint-a08": 1/12,
    "human-six-joint-a17": 1/6,
    "proposal-ensemble-se2-mean": 1/3,
}
ORDER = tuple(RULES)
ENDPOINTS = (ORDER[0], ORDER[-1])
MIDDLE = ORDER[1:-1]
OLD_HARD = TASK / "runtime/edge-target-explore/six-hard-closure/NAVTEST"
OLD_B = TASK / "runtime/edge-external/proposal-ensemble-exact-cpu/official/TEST"
OLD_NAVHARD = TASK / "runtime/edge-target-explore"
COVERAGE = {"TEST": 12146, "NAVHARD": 5912}


def prepare():
    HOME.mkdir(exist_ok=True, parents=True)
    historic = {}
    for arm, folder, hard in zip(ENDPOINTS, (OLD_HARD, OLD_B),
                                 ("navhard-b-control-decomposition", "ensemble-navhard-exact"), strict=True):
        v1 = folder / ("v1" if arm == ENDPOINTS[0] else "native-v1") / "complete.json"
        v2 = folder / ("v2" if arm == ENDPOINTS[0] else "native-v2") / "complete.json"
        navhard = OLD_NAVHARD / hard / "native/complete.json"
        historic[arm] = {key: bind(path) for key, path in (("v1", v1), ("v2", v2), ("navhard", navhard))}
    contract = {
        "plan": bind(PLAN), "program": bind(Path(__file__)), "shared_forward": bind(PACKAGE / "run_shared.py"),
        "assets": read(PACKAGE / "shared-models.json")["numeric_assets"],
        "fixed_score_columns": ["v1", "v2"], "fixed_epsilon": .008, "fixed_alpha": RULES, "past": historic,
        "registered_new_configurations": list(MIDDLE), "pending_prev_scope": "c4-e4-human-navhard-columns-report-v3",
    }
    unchanged(LOCK, contract)
    return contract


def issued(shard, block):
    torch.set_num_threads(1)
    index, _, aux = inputs(shard)
    freeze = read(LOCK)
    actor = SharedForward(freeze["assets"])
    discipline = tuple(Readout(tuple(freeze["fixed_score_columns"]), freeze["fixed_epsilon"], freeze["fixed_alpha"][name])
                       for name in ORDER)
    plans = np.empty((len(block), len(ORDER), 8, 3), np.float32)
    for start in range(0, len(block), 32):
        row = block[start:start+32]
        features = index.gather(row)
        history = torch.from_numpy(np.asarray(aux[row]).copy())
        for i in range(len(row)):
            observation = (features["z"][i:i+1], features["query"][i:i+1], history[i:i+1])
            plans[start+i] = torch.cat(actor.for_readouts(*observation, discipline)).numpy()
    return plans


def registered_endpoint(contract, arm, kind):
    item = contract["past"][arm][kind]
    path = TASK / item["path"]
    if bind(path) != item:
        raise ValueError("An originally executed endpoint receipt changed")
    doc = read(path)
    actual = doc["predictions"][arm]
    p = Path(actual["file"])
    if digest(p) != actual["sha256"]:
        raise ValueError("An originally executed endpoint physical prediction changed")
    return doc, p


def smoke():
    locked = prepare()
    fixture = TASK / "delivery/edge-g2-94-92/example-features.npz"
    torch.set_num_threads(1)
    forward = SharedForward(locked["assets"])
    with np.load(fixture, allow_pickle=False) as source:
        z, query, aux = (torch.from_numpy(source[k]) for k in ("z", "query", "aux"))
        tokens = source["tokens"].tolist()
    actual = torch.cat([
        torch.stack(forward.for_readouts(z[i:i+1], query[i:i+1], aux[i:i+1],
                                        tuple(Readout(("v1", "v2"), .008, RULES[name]) for name in ORDER)), dim=1)
        for i in range(len(tokens))
    ]).numpy()
    for arm in ENDPOINTS:
        _, path = registered_endpoint(locked, arm, "v1")
        predictions = read(path)
        reference = np.asarray([predictions[t] for t in tokens], np.float32)
        if not np.array_equal(reference.view(np.uint32), actual[:, ORDER.index(arm)].view(np.uint32)):
            raise ValueError("Same real engineering observations no longer reproduce the fixed endpoint")
    unchanged(HOME / "engineering.json", {"locked": bind(LOCK), "same_causal_fixture": bind(fixture), "n": len(tokens),
              "endpoint_bitwise_match": True, "intermediate_commands_all_finite": bool(np.isfinite(actual).all())})
    print("matched endpoint fixtures", len(tokens), flush=True)


def export(split):
    locked = prepare()
    mapping, tokens, _ = inputs(split)
    indices = np.argsort(mapping.coordinates[:, 0], kind="stable")
    with ProcessPoolExecutor(max_workers=10, mp_context=multiprocessing.get_context("spawn")) as pool:
        buffers = list(pool.map(partial(issued, split), np.array_split(indices, 10)))
    predicted = np.concatenate(buffers)[np.argsort(indices)]
    if len(set(tokens)) != COVERAGE[split] or not np.isfinite(predicted).all():
        raise ValueError("Missing actual complete causal benchmark inputs")
    kind = "v1" if split == "TEST" else "navhard"
    for arm in ENDPOINTS:
        _, path = registered_endpoint(locked, arm, kind)
        data = read(path)
        known = np.asarray([data[key] for key in tokens], np.float32)
        if not np.array_equal(known.view(np.uint32), predicted[:, ORDER.index(arm)].view(np.uint32)):
            raise ValueError("Shared feature replay changed a complete previously evaluated endpoint")
    destination = HOME / split
    destination.mkdir(exist_ok=True, parents=True)
    files = {}
    changes = {}
    for name in MIDDLE:
        array = predicted[:, ORDER.index(name)]
        path = destination / (name + ".json")
        unchanged(path, dict(zip(tokens.tolist(), array.tolist(), strict=True)))
        files[name] = bind(path)
        changes[name] = {
            arm: int((np.linalg.norm(array[..., :2] - predicted[:, ORDER.index(arm), :, :2], axis=-1).max(1) > .01).sum())
            for arm in ENDPOINTS
        }
    unchanged(destination / "forecasts.json", {"predictions": files, "cases": len(tokens),
              "exact_endpoint_full_population_matches": True, "position_changes_over_1cm": changes, "freeze": bind(LOCK)})


def score(kind):
    split = "NAVHARD" if kind == "navhard" else "TEST"
    home = HOME / split
    manifest = read(home / "forecasts.json")
    destination = home / kind
    if destination.is_dir():
        return
    with TemporaryDirectory(dir=home) as scratch:
        output = Path(scratch) / "score"
        cmd = [sys.executable, "-Bu", "src/score_policies.py", "--split", split, "--protocol", kind,
               "--workers", "17", "--verify-scenes", "16", "--output", str(output)]
        for name, artifact in manifest["predictions"].items():
            path = TASK / artifact["path"]
            if bind(path) != artifact:
                raise ValueError("An actual frozen intermediate command changed")
            cmd += ["--predictions", f"{name}={path}"]
        subprocess.run(cmd, cwd=TASK, check=True)
        output.rename(destination)


def paired_navhard(natives):
    from official import BINDING, HARD_MAPPING, load_cohort, load_mapping

    cohort = load_cohort(BINDING.read_bytes(), "NAVHARD")
    hard = load_mapping(HARD_MAPPING.read_bytes(), cohort, cohort)
    outputs = {}
    logs = None
    for arm, path in natives.items():
        metadata = read(path)
        row = metadata["models"][arm]
        csv = path.parent / arm / "per-scene.csv.gz"
        if digest(csv) != row["files_sha256"][csv.name]:
            raise ValueError("NavHard native matrix integrity failed")
        value = pd.read_csv(csv, dtype={"token": str}).set_index("token")
        if set(value.index) != set(cohort) or not value.index.is_unique:
            raise ValueError("Expected all grouped actual requests")
        scores = []
        current = []
        for first, window in hard.items():
            head = value.loc[list(first), "score"].to_numpy()
            follower = np.asarray([np.average(value.loc[list(f), "score"], weights=value.loc[list(f), "weight"])
                                   for f in zip(*window, strict=True)])
            scores.append(((head * follower).mean(), head.mean(), follower.mean()))
            current.append(str(value.loc[first[0], "log_name"]).rsplit("_", 2)[0])
        outputs[arm] = np.asarray(scores) * 100
        if not np.allclose(outputs[arm].mean(0), [row[k] for k in ("value", "stage1", "stage2")], atol=1e-8, rtol=0):
            raise ValueError("Did not reproduce official two-stage scores with EC")
        if len(set(current)) != 34 or (logs is not None and logs != current):
            raise ValueError("Native NavHard groups do not share the same source recordings")
        logs = current
    return {arm: {end: {kind: intervals((outputs[arm] - outputs[end])[:, i], np.asarray(logs))
                        for i, kind in enumerate(("overall", "stage1", "stage2"))}
                  for end in ENDPOINTS} for arm in MIDDLE}


def report():
    locked = prepare()
    native = {kind: HOME / ("NAVHARD" if kind == "navhard" else "TEST") / kind / "complete.json"
              for kind in ("v1", "v2", "navhard")}
    bank = {"TEST": read(HOME / "TEST/forecasts.json"), "NAVHARD": read(HOME / "NAVHARD/forecasts.json")}
    results = {arm: {} for arm in ORDER}
    for kind, p in native.items():
        split = "NAVHARD" if kind == "navhard" else "TEST"
        for arm in ORDER:
            if arm in ENDPOINTS:
                r, _ = registered_endpoint(locked, arm, kind)
                receipt = locked["past"][arm][kind]
            else:
                r = read(p)
                receipt = bind(p)
                if r["predictions"][arm]["sha256"] != bank[split]["predictions"][arm]["sha256"]:
                    raise ValueError("Changed source issued command or target score signature")
            datum = r["models"][arm]
            if (not r["full_split_covered"] or r["scenes"] != COVERAGE[split]
                    or (kind == "v2" and datum["metric_counts"]["two_frame_extended_comfort"] != 10040)
                    or (kind == "navhard" and r["groups"] != 225)):
                raise ValueError("Missing official benchmark population")
            results[arm][kind] = {k: datum[k] for k in ("value", "stage1", "stage2") if k in datum}
            results[arm][kind].update({"receipt": receipt, "forecast_sha256": r["predictions"][arm]["sha256"]})
    potential = {arm: [role for role, kind, target in (("A", "v1", 94), ("B", "v2", 92)) if results[arm][kind]["value"] >= target]
                 for arm in MIDDLE if results[arm]["navhard"]["value"] >= 45}
    for info in results.values():
        if info["v1"]["forecast_sha256"] != info["v2"]["forecast_sha256"]:
            raise ValueError("v1 and v2 are not reporting one same exact physical prediction")
    receipts = {n: TASK / row["navhard"]["receipt"]["path"] for n, row in results.items()}
    unchanged(HOME / "accepted.json", {"rules": bind(LOCK), "dose_order": list(ORDER),
              "complete_suites": results, "native_navhard_paired_34_recordings": paired_navhard(receipts),
              "new_trials": len(MIDDLE), "eligible_for_consideration": {key: value for key, value in potential.items() if value}})
    print({arm: [r[k]["value"] for k in ("v1", "v2", "navhard")] for arm, r in results.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "export", "score", "report"))
    parser.add_argument("--split", choices=tuple(COVERAGE))
    parser.add_argument("--protocol", choices=("v1", "v2", "navhard"))
    args = parser.parse_args()
    if args.action in ("smoke", "report"):
        {"smoke": smoke, "report": report}[args.action]()
    elif args.action == "export":
        export(args.split)
    else:
        score(args.protocol)
