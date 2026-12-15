"""Native v2 qualification for the unchanged human-BC reactive readouts and two pullbacks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import anchor_hug
from anchor_explore import TASK, digest, read, unchanged, validated_score
from bc_expand import bind
from human_v2_reactive_actor import load_policy
from navhard_a_search import inputs
from run_shared import Readout, SharedForward

HOME = TASK / "runtime/edge-target-explore/human-v2-reactive-transfer"
LOCK = HOME / "frozen.json"
PLAN = TASK / "research/edge-v2-reactive-transfer.md"
OLD = TASK / "runtime/edge-target-explore/human-navhard-columns/outcome.json"
PACKAGE = TASK / "delivery/edge-g2-ab-human"
PLUGIN = Path(__file__).with_name("human_v2_reactive_actor.py")
HUG_ROOT = TASK / "runtime/edge-evening/hugsim/corrected_heading_v1"
ORIGINAL = ("v2-e10-a00", "v2-e40-a00", "v2-e80-a00")
HARD = "human-v2-e40-a00"
LOW = "human-v2-e40-a17"
FULL = "human-v2-e40-a33"
COEFFICIENTS = {HARD: 0., LOW: 1/6, FULL: 1/3}
SIZES = {"TEST": 12146, "NAVHARD": 5912}


def prepare():
    HOME.mkdir(exist_ok=True, parents=True)
    assets = read(PACKAGE / "shared-models.json")["numeric_assets"]
    known = read(OLD)
    if any(known["official_target"][arm]["NavHard"]["value"] < 45 for arm in ORIGINAL):
        raise ValueError("This exact qualified NavHard actor roster changed")
    config = {"research": bind(PLAN), "authorized_program": bind(Path(__file__)), "numeric_assets": assets,
              "implementation": bind(PACKAGE / "run_shared.py"), "HUG_plugin": bind(PLUGIN),
              "previous_native_originals": {arm: known["official_target"][arm] for arm in ORIGINAL},
              "previous_branch": bind(OLD), "fixed_eps": .004, "fixed_score_columns": ["v2"],
              "coefficients": COEFFICIENTS, "closure_priority": [FULL, LOW, HARD],
              "first_HUG_full_budget": 2, "choose_HUG_using_only_full_native_NAVSIM_v2_and_NavHard": True}
    unchanged(LOCK, config)
    for arm, alpha in COEFFICIENTS.items():
        weights = HOME / "policies" / (arm + ".json")
        unchanged(weights, {"numeric_assets": assets, "implementation": config["implementation"],
                            "readout": {"score_columns": ["v2"], "epsilon": .004, "alpha": alpha}})
        entry = TASK / "runtime/edge-evening/policies" / arm / "hug-entry.json"
        unchanged(entry, {"kind": "custom", "method": arm, "weights": str(weights), "weights_sha256": digest(weights),
                          "plugin": str(PLUGIN), "plugin_sha256": digest(PLUGIN)})
    return config


def qualify_hard():
    frozen = prepare()
    target = HOME / "fixed-hard-v2"
    paths = {arm: info["v1"]["commands"] for arm, info in frozen["previous_native_originals"].items()}
    score_paths("TEST", "v2", target, paths)
    proof = {arm: validated_score(target / "complete.json", arm, artifact["sha256"], "v2")
             for arm, artifact in paths.items()}
    unchanged(HOME / "hard-v2-accepted.json", {"frozen": bind(LOCK), "native_v2": proof,
              "original_v1_and_NavHard": frozen["previous_native_originals"]})
    print("original硬轨 v2", {arm: item["value"] for arm, item in proof.items()}, flush=True)


def subcommands(split, shard):
    torch.set_num_threads(1)
    index, _, state = inputs(split)
    frozen = read(LOCK)
    act = SharedForward(frozen["numeric_assets"])
    rules = [Readout(("v2",), .004, frozen["coefficients"][arm]) for arm in COEFFICIENTS]
    sequence = np.empty((len(shard), len(rules), 8, 3), np.float32)
    for start in range(0, len(shard), 32):
        rows = shard[start:start+32]
        batch = index.gather(rows)
        history = torch.from_numpy(np.asarray(state[rows]).copy())
        for local in range(len(rows)):
            features = (batch["z"][local:local+1], batch["query"][local:local+1], history[local:local+1])
            sequence[start+local] = torch.cat(act.for_readouts(*features, rules)).numpy()
    return sequence


def export(split):
    frozen = prepare()
    mapper, tokens, _ = inputs(split)
    sort = np.argsort(mapper.coordinates[:, 0], kind="stable")
    with ProcessPoolExecutor(max_workers=10, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(partial(subcommands, split), np.array_split(sort, 10)))
    commands = np.concatenate(results)[np.argsort(sort)]
    if len(set(tokens)) != SIZES[split] or not np.isfinite(commands).all():
        raise ValueError("Incomplete actual production observations")
    old = frozen["previous_native_originals"]["v2-e40-a00"]["v1" if split == "TEST" else "NavHard"]["commands"]
    p = TASK / old["path"]
    if bind(p) != old:
        raise ValueError("Changed originally accepted exact hard command")
    data = read(p)
    expected = np.asarray([data[key] for key in tokens], np.float32)
    if not np.array_equal(expected.view(np.uint32), commands[:, 0].view(np.uint32)):
        raise ValueError("Common forward did not reproduce all known .004 v2-only hard trajectories")
    scope = HOME / split
    files = {}
    differences = {}
    for i, arm in enumerate((LOW, FULL), 1):
        out = scope / (arm + ".json")
        unchanged(out, dict(zip(tokens.tolist(), commands[:, i].tolist(), strict=True)))
        files[arm] = bind(out)
        differences[arm] = int((np.linalg.norm(commands[:, i, :, :2] - expected[..., :2], axis=-1).max(1) > .01).sum())
    unchanged(scope / "exports.json", {"predictions": files, "reproduced_hard_all_bitwise": old,
              "population": len(tokens), "changed_above_1cm_vs_hard": differences, "frozen": bind(LOCK)})


def score_paths(split, protocol, target, paths):
    if target.is_dir():
        return
    with TemporaryDirectory(dir=target.parent) as scratch:
        native = Path(scratch) / "official"
        cmd = [sys.executable, "-Bu", "src/score_policies.py", "--protocol", protocol, "--split", split,
               "--workers", "17", "--verify-scenes", "16", "--output", str(native)]
        for arm, signed in paths.items():
            p = TASK / signed["path"]
            if bind(p) != signed:
                raise ValueError("Native scoring input diverged from the frozen issued commands")
            cmd += ["--predictions", f"{arm}={p}"]
        subprocess.run(cmd, cwd=TASK, check=True)
        native.rename(target)


def score(protocol):
    split = "NAVHARD" if protocol == "navhard" else "TEST"
    scope = HOME / split
    score_paths(split, protocol, scope / protocol, read(scope / "exports.json")["predictions"])


def select():
    frozen = prepare()
    prior = read(HOME / "hard-v2-accepted.json")
    selected = {}
    names = {HARD: "v2-e40-a00", LOW: LOW, FULL: FULL}
    prior_hard = frozen["previous_native_originals"][names[HARD]]
    for arm in COEFFICIENTS:
        if arm == HARD:
            values = {"v1": prior_hard["v1"]["value"], "v2": prior["native_v2"][names[HARD]]["value"],
                      "NavHard": prior_hard["NavHard"]["value"], "v1_receipt": prior_hard["v1"]["native"],
                      "v2_receipt": bind(HOME / "fixed-hard-v2/complete.json"), "NavHard_receipt": prior_hard["NavHard"]["native"],
                      "TEST": prior_hard["v1"]["commands"], "NAVHARD": prior_hard["NavHard"]["commands"]}
            if values["TEST"]["sha256"] != prior["native_v2"][names[HARD]]["forecast_sha256"]:
                raise ValueError("Original v1 and new v2 must point to one whole prediction")
        else:
            forecast = read(HOME / "TEST/exports.json")["predictions"][arm]
            navhard = read(HOME / "NAVHARD/exports.json")["predictions"][arm]
            a, b, c = (HOME / x / "complete.json" for x in ("TEST/v1", "TEST/v2", "NAVHARD/navhard"))
            native_hard = read(c)
            if (native_hard["groups"] != 225 or native_hard["scenes"] != 5912 or not native_hard["full_split_covered"]
                    or native_hard["predictions"][arm]["sha256"] != navhard["sha256"]):
                raise ValueError("New closed-loop candidate missing whole real native NavHard")
            values = {"v1": validated_score(a, arm, forecast["sha256"], "v1")["value"],
                      "v2": validated_score(b, arm, forecast["sha256"], "v2")["value"],
                      "NavHard": native_hard["models"][arm]["value"], "v1_receipt": bind(a), "v2_receipt": bind(b),
                      "NavHard_receipt": bind(c), "TEST": forecast, "NAVHARD": navhard}
        path = HOME / "policies" / (arm + ".json")
        values.update({"policy": bind(path), "HUG_entry": bind(TASK / "runtime/edge-evening/policies" / arm / "hug-entry.json"),
                       "B_dual_eligible": values["v2"] >= 92 and values["NavHard"] >= 45})
        selected[arm] = values
    primary = next((arm for arm in (FULL, LOW, HARD) if selected[arm]["B_dual_eligible"]), None)
    control = HARD if primary in (LOW, FULL) else None
    signup = {"primary_436": primary, "hard_control_436": control, "exact_roles": selected,
              "only_one_combination_nominated": True, "maximum_full_runs": 2, "rule": bind(LOCK),
              "no_HUG_used_for_nomination": True}
    unchanged(HOME / "selection.json", signup)
    print(primary, control, {arm: {p: v[p] for p in ("v1", "v2", "NavHard", "B_dual_eligible")}
                           for arm, v in selected.items()}, flush=True)
    return signup


def model(arm):
    return arm, HOME / "policies" / (arm + ".json")


def proof(arm):
    freeze = prepare()
    folder = HOME / "hug-proofs"
    if arm == HARD:
        ready = read(HOME / "hard-v2-accepted.json")
        asset = ready["original_v1_and_NavHard"]["v2-e40-a00"]["v1"]["commands"]
    else:
        qualified = read(HOME / "selection.json")
        if qualified["primary_436"] != arm:
            raise ValueError("Only the frozen newly qualified interpolated policy can close the loop")
        asset = qualified["exact_roles"][arm]["TEST"]
    name, weights = model(arm)
    if name != arm or bind(TASK / asset["path"]) != asset:
        raise ValueError("Changed official prediction before live bridge")
    torch.set_num_threads(1)
    actor = load_policy(weights)
    true = read(TASK / asset["path"])
    with np.load(PACKAGE.parent / "edge-g2-94-92/example-features.npz", allow_pickle=False) as observed:
        x, q, h = [torch.from_numpy(observed[k]) for k in ("z", "query", "aux")]
        for i, token in enumerate(observed["tokens"].tolist()):
            value = actor(x[i:i+1], q[i:i+1], h[i:i+1]).numpy()[0]
            if not np.array_equal(value.view(np.uint32), np.asarray(true[token], np.float32).view(np.uint32)):
                raise ValueError("The online HUG actor differs from actual native v1/v2 poses")
    unchanged(folder / (arm + ".json"), {"checkpoint": digest(weights), "actor": digest(PLUGIN),
              "forecast": asset, "program": freeze["implementation"], "real_observations": 8, "bitwise": True})


def launch(phase, selected, node):
    if phase == "smoke":
        arm = selected
    else:
        if not socket.gethostname().startswith(node + "-"):
            raise ValueError("HUG full must execute on its explicitly authorized DLC")
        result = read(HOME / "selection.json")
        arm = result["primary_436" if selected == "primary" else "hard_control_436"]
        if not arm:
            print("Registered closure role was ineligible", flush=True)
            return
        proof_path = HUG_ROOT / arm / "smoke/complete.json"
        check = read(proof_path)
        if check["scenes"] != 1 or check["devices"] != 1 or check["arm"] != arm:
            raise ValueError("No exact same-actor true DSW smoke")
    proof(arm)
    fixed = HOME / "policies" / (arm + "-hug-authority.json")
    unchanged(fixed, {"full_nomination": arm, "prior": bind(LOCK), "reactive_transfer_exact_actuation": True})
    with (patch.object(anchor_hug, "ROOT", HOME), patch.object(anchor_hug, "model", model),
          patch.object(anchor_hug, "ACTOR", PLUGIN), patch.object(anchor_hug, "SELECTION", fixed)):
        anchor_hug.launch(arm, phase)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "hard-v2", "export", "score", "select", "hug-smoke", "hug-full"))
    parser.add_argument("--split", choices=tuple(SIZES))
    parser.add_argument("--protocol", choices=("v1", "v2", "navhard"))
    parser.add_argument("--arm", choices=tuple(COEFFICIENTS))
    parser.add_argument("--role", choices=("primary", "hard-control"))
    parser.add_argument("--node", choices=("dlch36bkb1sl1c3u", "dlc1y655hnd6ohva"))
    args = parser.parse_args()
    if args.action in ("prepare", "hard-v2", "select"):
        {"prepare": prepare, "hard-v2": qualify_hard, "select": select}[args.action]()
    elif args.action == "export":
        export(args.split)
    elif args.action == "score":
        score(args.protocol)
    else:
        launch(args.action[4:], args.arm if args.action.endswith("smoke") else args.role, args.node)
