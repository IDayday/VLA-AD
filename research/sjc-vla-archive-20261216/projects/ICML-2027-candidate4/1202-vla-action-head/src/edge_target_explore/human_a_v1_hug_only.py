"""Compare two fixed human-reference A pullbacks on the full native v1 test set."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import torch

TASK = Path(__file__).resolve().parents[2]
PACKAGE = TASK / "delivery/edge-g2-ab-human"
for folder in (TASK / "src/edge_target_explore", PACKAGE):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from anchor_explore import read, unchanged, validated_score
from bc_expand import array, bind
from human_v2_reactive import score_paths
from human_v2_reactive_paired import verify_per_scene
from navhard_a_search import inputs
from navhard_selector_actor import checked
from navhard_selector_fit import intervals
from run_shared import Readout, SharedForward

HOME = TASK / "runtime/edge-target-explore/human-a-v1-hug-only"
PRIOR = TASK / "runtime/edge-target-explore/human-same-anchor-ab"
PROGRAM = Path(__file__).resolve()
PROTOCOL = PACKAGE / "run_shared.py"
LABELS = {"e10-a00": 0., "e10-a17": 1/6, "e10-a25": 1/4, "e10-a33": 1/3}
ADDED = ("e10-a25", "e10-a33")
ORDER = ("e10-a33", "e10-a25", "e10-a17")


def full_name(name):
    return "human-six-" + name


def checkpoint(name):
    return HOME / "policies" / (name + ".json")


def prepare():
    release = PACKAGE / "shared-models.json"
    source = PRIOR / "v1-accepted.json"
    baseline = read(source)
    known = {name: baseline["tested"][name] for name in ("e10-a00", "e10-a17")}
    old = read(PRIOR / "initial/TEST/exports.json")["forecasts"]
    frozen = {"plan": bind(TASK / "research/edge-human-a-v1-hug-only.md"),
              "program": bind(PROGRAM), "same_numeric_assets": read(release)["numeric_assets"],
              "common_forward": bind(PROTOCOL), "deployed_roles": bind(release),
              "prior_A_qualifications": bind(source), "reference_forecasts": {name: old[name] for name in known},
              "reference_v1": known, "fixed_v1_epsilon": .001, "fixed_alpha": LABELS,
              "new_native_protocols": ["NAVTEST v1"], "HUG_priority": list(ORDER), "v1_minimum": 94.,
              "max_additional_HUG_trials": 1,
              "HUG_allowed": "Only with independent 16-PPU capacity after in-flight A/NavSafe work, when no B with v2>=92/NavHard>=45 has HUG>=.45 and no qualifying A/B has complete NavSafe>=70"}
    unchanged(HOME / "frozen.json", frozen)
    for name in ORDER:
        unchanged(checkpoint(name), {"numeric_assets": frozen["same_numeric_assets"],
                  "implementation": frozen["common_forward"], "readout": {"score_columns": ["v1"],
                  "epsilon": .001, "alpha": LABELS[name]}})
    return frozen


def readout(alpha):
    return Readout(("v1",), .001, alpha)


def load_policy(checkpoint_path, device=None):
    policy = read(Path(checkpoint_path))
    checked(policy["implementation"])
    rule = policy["readout"]
    if rule != {"score_columns": ["v1"], "epsilon": .001, "alpha": rule["alpha"]} or rule["alpha"] not in (1/6, 1/4, 1/3):
        raise ValueError("Expected one of the signed human-reference v1 pullbacks")
    forward = SharedForward(policy["numeric_assets"])

    def predict(z, query, aux):
        return forward(z, query, aux, **rule)

    return predict


def float_bits(poses):
    return np.asarray(poses, np.float32).view(np.uint32)


def fixture():
    frozen = prepare()
    torch.set_num_threads(1)
    actor = SharedForward(frozen["same_numeric_assets"])
    configs = [readout(value) for value in LABELS.values()]
    prior = []
    for signed in frozen["reference_forecasts"].values():
        prior.append(read(checked(signed)))
    actors = [load_policy(checkpoint(name)) for name in ADDED]
    source = PACKAGE.parent / "edge-g2-94-92/example-features.npz"
    with np.load(source, allow_pickle=False) as d:
        z, q, aux = (torch.from_numpy(d[key]) for key in ("z", "query", "aux"))
        for i, key in enumerate(d["tokens"].tolist()):
            f = z[i:i+1], q[i:i+1], aux[i:i+1]
            issued = actor.for_readouts(*f, configs)
            controls = [poses[key] for poses in prior]
            independent = [predict(*f).numpy()[0] for predict in actors]
            if any(not np.array_equal(float_bits(a.numpy()[0]), float_bits(b))
                   for a, b in zip(issued, (*controls, *independent), strict=True)):
                raise ValueError("A existing and candidate path-loaded actors disagree on the real fixture")
    unchanged(HOME / "real-fixture.json", {"same_observations": bind(source), "actual_frames": len(z),
              "baseline_A_and_alpha_1_6_all_bitwise": True, "both_new_path_loaded_actors_bitwise": True,
              "frozen": bind(HOME / "frozen.json")})


def slice_commands(rows):
    torch.set_num_threads(1)
    mapper, _, states = inputs("TEST")
    forward = SharedForward(read(HOME / "frozen.json")["same_numeric_assets"])
    configs = [readout(value) for value in LABELS.values()]
    commands = np.empty((len(rows), len(configs), 8, 3), np.float32)
    for start in range(0, len(rows), 32):
        batch = rows[start:start + 32]
        features = mapper.gather(batch)
        aux = torch.from_numpy(np.asarray(states[batch]).copy())
        for local in range(len(batch)):
            f = features["z"][local:local+1], features["query"][local:local+1], aux[local:local+1]
            commands[start + local] = torch.cat(forward.for_readouts(*f, configs)).numpy()
    return commands


def export():
    frozen = prepare()
    mapper, keys, _ = inputs("TEST")
    order = np.argsort(mapper.coordinates[:, 0], kind="stable")
    workers = 10
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        commands = np.concatenate(list(pool.map(slice_commands, np.array_split(order, workers))))[np.argsort(order)]
    if len(set(keys)) != 12146 or not np.isfinite(commands).all():
        raise ValueError("Complete actual NAVTEST observation coverage required")
    prior = frozen["reference_forecasts"]
    for col, (name, signed) in enumerate(prior.items()):
        expected = read(checked(signed))
        if not np.array_equal(float_bits(commands[:, col]), float_bits([expected[key] for key in keys])):
            raise ValueError("Existing A command differed before scoring the new readouts: " + name)
    artifacts, changes = {}, {}
    for name in ADDED:
        motion = commands[:, tuple(LABELS).index(name)]
        output = HOME / "TEST" / (name + ".json")
        unchanged(output, dict(zip(keys.tolist(), motion.tolist(), strict=True)))
        artifacts[name] = bind(output)
        changes[name] = int((np.linalg.norm(motion[..., :2] - commands[:, 0, :, :2], axis=-1).max(1) > .01).sum())
    unchanged(HOME / "TEST/exports.json", {"forecasts": artifacts, "full_previous_commands_bitwise": prior,
              "true_observations": len(keys), "changed_more_than_1cm_vs_A": changes, "frozen": bind(HOME / "frozen.json")})


def score_and_nominate():
    frozen = prepare()
    new = read(HOME / "TEST/exports.json")["forecasts"]
    native = HOME / "TEST/v1"
    score_paths("TEST", "v1", native, new)
    score_sources = {name: bind(native / "complete.json") for name in new}
    for name, known in frozen["reference_v1"].items():
        signed = {"path": known["native_receipt"], "sha256": known["native_receipt_sha256"]}
        score_sources[name] = signed
    tokens, logs = (array("TEST", k).astype(str) for k in ("token", "session"))
    if (len(tokens), len(set(tokens)), len(set(logs))) != (12146, 12146, 44):
        raise ValueError("Actual official NAVTEST has an unexpected recording roster")
    forecasts = {**frozen["reference_forecasts"], **new}
    metrics, values, rows = {}, {}, {}
    for name, signed in score_sources.items():
        metrics[name] = validated_score(checked(signed), name, forecasts[name]["sha256"], "v1")
        _, data, scene, rows[name] = verify_per_scene(signed, name, "v1")
        if not scene.index.is_unique or set(scene.index) != set(tokens):
            raise ValueError("Native v1 pairing requires the same complete request roster")
        values[name] = scene.loc[tokens, "score"].to_numpy() * 100
        if not np.isclose(values[name].mean(), data["value"], atol=1e-8, rtol=0):
            raise ValueError("Native v1 mean and paired row reconstruction differ")
    selected = next((name for name in ORDER if metrics[name]["value"] >= 94), None)
    details = {"name": selected, "full_nomination": full_name(selected) if selected else None,
               "NAVTEST_v1": metrics, "forecasts": forecasts, "per_scene": rows, "scenes": 12146, "recordings": 44,
               "paired_v1_against_released_A": {name: intervals(values[name] - values["e10-a00"], logs) for name in ORDER},
               "candidate_checkpoint": bind(checkpoint(selected)) if selected else None, "actor": bind(PROGRAM),
               "qualification_only_HUG_release_separate": True, "frozen": bind(HOME / "frozen.json")}
    if selected:
        weights = checkpoint(selected)
        entry = TASK / "runtime/edge-evening/policies" / full_name(selected) / "hug-entry.json"
        unchanged(entry, {"kind": "custom", "method": full_name(selected), "weights": str(weights),
                 "weights_sha256": bind(weights)["sha256"], "plugin": str(PROGRAM), "plugin_sha256": bind(PROGRAM)["sha256"]})
        details["HUG_entry"] = bind(entry)
    unchanged(HOME / "v1-accepted.json", details)
    print({"qualified_for_conditional_HUG": selected, "all_native_v1": {name: value["value"] for name, value in metrics.items()}}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "fixture", "export", "score"))
    {"prepare": prepare, "fixture": fixture, "export": export, "score": score_and_nominate}[parser.parse_args().step]()
