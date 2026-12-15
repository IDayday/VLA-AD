"""Run the five preregistered protocol readouts through the exact shared-human A/B actor."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from anchor_explore import TASK, digest, read, unchanged
from bc_expand import array, atomic_file, bind, mapper
from human_same_anchor_study import ROOT as PRIOR
from navhard_a_search import inputs
from navhard_selector_fit import intervals

sys.path.insert(0, str(TASK / "delivery/edge-g2-ab-human"))
from run_shared import Readout, SharedForward

HOME = TASK / "runtime/edge-target-explore/human-navhard-columns"
LOCK = HOME / "frozen.json"
PRIOR_NATIVE = PRIOR / "selected-transfer/navhard-accepted.json"
PLAN = TASK / "research/edge-navhard-human-columns.md"
IDM = Path(__file__).with_name("human_navhard_columns_idm.py")
PACKAGE = TASK / "delivery/edge-g2-ab-human"
SOURCE = TASK / "runtime/edge-target-explore/navhard-six-drivor/source"
ANCHOR_FACTORIAL = TASK / "runtime/edge-target-explore/navhard-six-anchor-factorial/accepted.json"
RULES = {
    "v2-e10-a00": Readout(("v2",), .001, 0.),
    "v2-e40-a00": Readout(("v2",), .004, 0.),
    "v2-e80-a00": Readout(("v2",), .008, 0.),
    "joint-e10-a00": Readout(("v1", "v2"), .001, 0.),
    "joint-e25-a00": Readout(("v1", "v2"), .0025, 0.),
}
CANDIDATES = tuple(RULES)
CONTROLS = {
    "A-v1-e10-a00": Readout(("v1",), .001, 0.),
    "six-BC-hard-e80": Readout(("v1", "v2"), .008, 0.),
}
NAMES = (*CANDIDATES, *CONTROLS)
SIZES = {"TEST": 12146, "NAVHARD": 5912, "B": 256, "C": 256}


def prepare():
    HOME.mkdir(parents=True, exist_ok=True)
    numeric = read(PACKAGE / "shared-models.json")["numeric_assets"]
    panels = {role: bind(SOURCE / role / "forecasts.json") for role in ("B", "C")}
    groups = [read(TASK / panels[role]["path"])["population"] for role in panels]
    if any(len(g["tokens"]) != 256 or len(set(g["tokens"])) != 256 for g in groups):
        raise ValueError("Incomplete prior message-frozen TRAIN panels")
    if set(groups[0]["sessions"]) & set(groups[1]["sessions"]):
        raise ValueError("Expected disjoint source recordings")
    rules = {key: {"score_columns": list(rule.score_columns), "epsilon": rule.epsilon, "alpha": rule.alpha}
             for key, rule in {**RULES, **CONTROLS}.items()}
    frozen = {"research": bind(PLAN), "program": bind(Path(__file__)), "forward": bind(PACKAGE / "run_shared.py"),
              "numeric_assets": numeric, "native_IDM_source": bind(IDM), "source": panels, "rules": rules, "target_trials": list(CANDIDATES),
              "qualification": {"NAVTEST_v1": 94, "NavHard": 45},
              "activate_only_if_prior_nine_all_below_45": str(PRIOR_NATIVE.relative_to(TASK))}
    unchanged(LOCK, frozen)
    return frozen


def authority():
    frozen = prepare()
    result = read(PRIOR_NATIVE)
    return frozen, not result["ruling"]["qualified_v1_and_NavHard"]


def data(split):
    if split in ("B", "C"):
        return mapper("TRAIN"), array("TRAIN", "token").astype(str), array("TRAIN", "aux")
    return inputs(split)


def issue(split, block):
    torch.set_num_threads(1)
    m, _, state = data(split)
    frozen = read(LOCK)
    actor = SharedForward(frozen["numeric_assets"])
    configurations = [frozen["rules"][name] for name in NAMES]
    rules = tuple(Readout(tuple(r["score_columns"]), r["epsilon"], r["alpha"]) for r in configurations)
    collect = split in ("B", "C")
    saved = np.empty((len(block), len(rules), 8, 3), np.float32)
    raw_slots = []
    if collect:
        underlying = actor.ensemble.original.apply
        def inspect(poses, score, rule):
            command = underlying(poses, score, rule)
            raw = poses[0, :64]
            matches = np.flatnonzero((raw.view(np.uint32) == command[0].view(np.uint32)).all(axis=(1, 2)))
            if not len(matches):
                raise ValueError("At alpha zero, selected command must be one frozen whole candidate")
            raw_slots.append(int(matches[0]))
            return command
        actor.ensemble.original.apply = inspect
    for start in range(0, len(block), 32):
        selected = block[start:start+32]
        observed = m.gather(selected)
        aux = torch.from_numpy(np.asarray(state[selected]).copy())
        for local in range(len(selected)):
            scene = (observed["z"][local:local+1], observed["query"][local:local+1], aux[local:local+1])
            saved[start+local] = torch.cat(actor.for_readouts(*scene, rules)).numpy()
    slots = np.asarray(raw_slots, dtype=np.int16).reshape((len(block), 6, len(rules))) if collect else None
    return saved, slots


def export(split):
    frozen, active = authority()
    if not active:
        return
    if split in ("TEST", "NAVHARD") and not meaningful_source():
        return
    m, every_token, _ = data(split)
    lookup = {token: i for i, token in enumerate(every_token)}
    source = split in ("B", "C")
    roster = read(SOURCE / split / "forecasts.json")["population"] if source else {"tokens": every_token.tolist()}
    tokens = roster["tokens"]
    ids = np.asarray([lookup[k] for k in tokens])
    if len(set(tokens)) != SIZES[split]:
        raise ValueError("Wrong number of causal observations")
    order = np.argsort(m.coordinates[ids, 0], kind="stable")
    selections = [ids[block] for block in np.array_split(order, 8)]
    with ProcessPoolExecutor(max_workers=len(selections), mp_context=multiprocessing.get_context("spawn")) as pool:
        packs = list(pool.map(partial(issue, split), selections))
    back = np.argsort(order)
    stacked = np.concatenate([x[0] for x in packs])[back]
    if not np.isfinite(stacked).all():
        raise ValueError("Nonfinite commanded trajectory")
    where = HOME / split
    where.mkdir(exist_ok=True, parents=True)
    names = NAMES
    native = {}
    changes = {}
    if source:
        slots = np.concatenate([x[1] for x in packs])[back]
        datafile = where / "commands.npz"
        atomic_file(datafile, lambda f: np.savez(f, tokens=tokens, commands=stacked, slots=slots, names=names))
        unchanged(where / "tokens.json", {"tokens": tokens})
        old_file = SOURCE / split / "commands.npz"
        old_receipt = read(SOURCE / split / "forecasts.json")
        if bind(old_file) != old_receipt["commands"]:
            raise ValueError("The frozen prior source control changed")
        with np.load(old_file, allow_pickle=False) as old:
            if not np.array_equal(old["six-hard-mean"].view(np.uint32), stacked[:, -1].view(np.uint32)):
                raise ValueError("Shared actor did not exactly reproduce the source BC-hard control")
        for i, name in enumerate(CANDIDATES):
            changes[name] = {"any_non_A_slot": int((slots[:, :, i] != slots[:, :, -2]).any(1).sum()),
                             "any_non_large_eps_joint_slot": int((slots[:, :, i] != slots[:, :, -1]).any(1).sum()),
                             "beyond_1cm_vs_A": int((np.linalg.norm(stacked[:, i, :, :2]-stacked[:, -2, :, :2], axis=-1).max(1) > .01).sum())}
        controls = {"source_command_bank": bind(datafile), "known_BC_hard_exact": bind(old_file), "source_slots": changes,
                    "recordings": roster["sessions"]}
    else:
        priority = PRIOR / "initial" / split
        previous = read(priority / "exports.json")["forecasts"]
        legacy_a = previous[read(PRIOR / "selected-transfer/frozen.json")["name"]]
        same_a = read(TASK / legacy_a["path"])
        if not np.array_equal(np.asarray([same_a[k] for k in tokens], np.float32).view(np.uint32), stacked[:, -2].view(np.uint32)):
            raise ValueError("A shared forward did not reproduce the exact same prior forecasts")
        old = priority / ("v1" if split == "TEST" else "navhard") / "complete.json"
        controls = {"A": bind(old), "A_exact_commands": legacy_a}
        native_hard = read(ANCHOR_FACTORIAL)["native_forecasts_by_rule"]["e80-d000"]
        native_form = native_hard["v1" if split == "TEST" else "navhard"]
        hard_asset = native_form["forecast"]
        prior_hard = read(TASK / hard_asset["path"])
        if not np.array_equal(np.asarray([prior_hard[k] for k in tokens], np.float32).view(np.uint32), stacked[:, -1].view(np.uint32)):
            raise ValueError("Shared actor did not reproduce deployed six-hard positions and heading")
        old_hard = bind(TASK / native_form["native_receipt"]) if split == "TEST" else native_form["native"]
        previous = {name: (bind(old), item) for name, item in previous.items()}
        previous[native_form["official_name"]] = (old_hard, hard_asset)
        old_values = {}
        for name, (_, item) in previous.items():
            path = TASK / item["path"]
            if bind(path) != item:
                raise ValueError("Potential bitwise reuse candidate changed after its official run")
            forecasts = read(path)
            old_values[name] = np.asarray([forecasts[t] for t in tokens], np.float32).view(np.uint32)

    aliases = {}
    paths_to_score = {}
    for i, name in enumerate(names if source else CANDIDATES):
        duplicate = next((earlier for earlier, array_data in aliases.items()
                          if np.array_equal(stacked[:, i].view(np.uint32), array_data.view(np.uint32))), None)
        if duplicate is not None:
            native[name] = {"alias": duplicate}
            continue
        if not source:
            prior_name = next((label for label, pose in old_values.items()
                               if np.array_equal(stacked[:, i].view(np.uint32), pose)), None)
            if prior_name is not None:
                receipt, actual = previous[prior_name]
                native[name] = {"prior_arm": prior_name, "prior_native": receipt, "commands": actual}
                aliases[name] = stacked[:, i]
                continue
        destination = where / (name+".json")
        unchanged(destination, dict(zip(tokens, stacked[:, i].tolist(), strict=True)))
        native[name] = {"commands": bind(destination)}
        paths_to_score[name] = native[name]["commands"]
        aliases[name] = stacked[:, i]
    unchanged(where / "exports.json", {"freeze": bind(LOCK), "frames": len(tokens), "arms": native,
              "unique_new_physical_forecasts": paths_to_score, **controls})


def native(split, location):
    protocol = "navhard" if split == "NAVHARD" else "v1"
    document = read(location / "exports.json")
    output = location / "native"
    if not document["unique_new_physical_forecasts"] or output.is_dir():
        return
    with TemporaryDirectory(dir=location) as temp:
        scratch = Path(temp) / "native"
        argv = [sys.executable, "-Bu", "src/score_policies.py", "--split", split, "--protocol", protocol,
                "--workers", "16", "--verify-scenes", "8", "--output", str(scratch)]
        for name, asset in document["unique_new_physical_forecasts"].items():
            if bind(TASK / asset["path"]) != asset:
                raise ValueError("Actual commands changed after forecast")
            argv += ["--predictions", f"{name}={TASK / asset['path']}"]
        subprocess.run(argv, cwd=TASK, check=True)
        scratch.rename(output)


def score_source_commands(location, tokens, actual, workers):
    keys = np.asarray(tokens)
    shape = actual.shape[:2]
    candidates = np.broadcast_to(np.arange(shape[1]), shape).copy()
    pack = location / "logged-candidates.npz"
    if not pack.is_file():
        atomic_file(pack, lambda f: np.savez(f, tokens=keys, poses=actual, candidate_ids=candidates))
    with np.load(pack, allow_pickle=False) as saved:
        if (not np.array_equal(saved["tokens"], keys) or not np.array_equal(saved["candidate_ids"], candidates)
                or not np.array_equal(saved["poses"].view(np.uint32), actual.view(np.uint32))):
            raise ValueError("Changed source candidate bank after physics registration")
    logged = location / "native-v1"
    if not logged.is_dir():
        with TemporaryDirectory(dir=location) as temp:
            staged = Path(temp) / "native"
            subprocess.run([sys.executable, "-Bu", "src/score_candidates.py", "--split", "TRAIN", "--protocol", "v1",
                            "--input", str(pack), "--workers", str(workers), "--batch-size", str(shape[1]),
                            "--verify-per-scene", "1", "--output", str(staged)], cwd=TASK, check=True)
            staged.rename(logged)
    receipt = read(logged / "complete.json")
    metrics = logged / "metrics.npy"
    if (receipt["input_sha256"] != digest(pack) or receipt["scenes"] != shape[0] or receipt["verified"] != shape[0]
            or receipt["files_sha256"]["metrics.npy"] != digest(metrics)
            or not np.array_equal(np.load(logged / "tokens.npy", allow_pickle=False), keys)
            or not np.array_equal(np.load(logged / "candidate_ids.npy", allow_pickle=False), candidates)):
        raise ValueError("TRAIN v1 did not replay the same issued whole trajectories")
    v1 = np.load(metrics, allow_pickle=False)[:, :, receipt["metric_names"].index("score")] * 100
    reactive = location / "reactive.npz"
    if not reactive.is_file():
        subprocess.run([sys.executable, "-Bu", str(IDM), str(pack), str(reactive), "--workers", str(workers)], cwd=TASK, check=True)
    with np.load(reactive, allow_pickle=False) as data:
        if not np.array_equal(data["tokens"], keys) or data["score"].shape != shape:
            raise ValueError("The isolated source IDM replay did not cover the exact original observations")
        idm, distinct = data["score"], data["distinct"].tolist()
    if not np.isfinite(v1).all() or not np.isfinite(idm).all():
        raise ValueError("Nonfinite source physical scores")
    return v1, idm, distinct, {"logged_v1": bind(logged / "complete.json"), "reactive": bind(reactive)}


def score_source(role):
    frozen, active = authority()
    if not active:
        return
    location = HOME / role
    bank = read(location / "exports.json")
    path = location / "commands.npz"
    if bind(path) != bank["source_command_bank"]:
        raise ValueError("Changed whole source commands")
    with np.load(path, allow_pickle=False) as found:
        tokens = found["tokens"].tolist()
        names = found["names"].tolist()
        actual = found["commands"]
    v1, idm, distinct, proof = score_source_commands(location, tokens, actual, 16)
    sessions = np.asarray(bank["recordings"])
    metrics = {name: {"v1": float(v1[:, i].mean()), "IDM_no_EC": float(idm[:, i].mean()),
                      "v1_delta_A": intervals(v1[:, i] - v1[:, -2], sessions),
                      "IDM_delta_A": intervals(idm[:, i] - idm[:, -2], sessions),
                      "IDM_delta_BC_hard": intervals(idm[:, i] - idm[:, -1], sessions)}
               for i, name in enumerate(names)}
    unchanged(location / "accepted.json", {"source": frozen["source"][role], "forecasts": bind(location / "exports.json"),
              "matched_real_source_IDM": True, "frames": len(tokens), "recordings": len(set(sessions)),
              "measurements": metrics, "native_v1": proof, "distinct_native_trajectories": sum(distinct)})
    print(role, metrics, flush=True)


def meaningful_source():
    return any(item["beyond_1cm_vs_A"] > 0
               for s in ("B", "C") for item in read(HOME / s / "exports.json")["source_slots"].values())


def target(split):
    _, active = authority()
    if active and meaningful_source():
        native(split, HOME / split)


def report():
    _, active = authority()
    if not active:
        unchanged(HOME / "outcome.json", {"prior_qualified": True, "terminated": True})
        return
    evidence = {s: bind(HOME / s / "accepted.json") for s in ("B", "C")}
    if not meaningful_source():
        unchanged(HOME / "outcome.json", {"source": evidence, "no_material_source_motion": True, "terminated": True})
        return
    outputs = {n: {} for n in CANDIDATES}
    native_files = {}
    for split in ("TEST", "NAVHARD"):
        home = HOME / split
        observed = read(home / "exports.json")["arms"]
        newly = home / "native/complete.json"
        if newly.is_file():
            native_files[split] = bind(newly)
        for name in outputs:
            original = observed.get(observed[name].get("alias", name))
            old = original.get("prior_native")
            receipt = read(TASK / old["path"]) if old else read(newly)
            label = original.get("prior_arm", observed[name].get("alias", name))
            metrics = receipt["models"][label]
            if (receipt["scenes"] != SIZES[split] or not receipt["full_split_covered"]
                    or (split == "NAVHARD" and receipt["groups"] != 225)
                    or receipt["predictions"][label]["sha256"] != original["commands"]["sha256"]):
                raise ValueError("Expected exact forecast and full native target aggregation")
            key = "v1" if split == "TEST" else "NavHard"
            outputs[name][key] = {k: metrics[k] for k in ("value", "stage1", "stage2") if k in metrics}
            outputs[name][key].update({"commands": original["commands"], "native": old or native_files[split], "native_arm": label})
    qualified = [name for name, row in outputs.items() if row["v1"]["value"] >= 94 and row["NavHard"]["value"] >= 45]
    winner = max(qualified, key=lambda n: (outputs[n]["NavHard"]["value"], outputs[n]["v1"]["value"])) if qualified else None
    unchanged(HOME / "outcome.json", {"freeze": bind(LOCK), "source": evidence, "native": native_files,
              "full_target_trials": len(CANDIDATES), "official_target": outputs, "possible_new_A": winner})
    print(winner, {n: (r["v1"]["value"], r["NavHard"]["value"]) for n, r in outputs.items()}, flush=True)


def smoke():
    freeze = prepare()
    role = "C"
    examples = read(SOURCE / role / "forecasts.json")["population"]["tokens"][:4]
    _, keys, _ = data(role)
    index = {k: i for i, k in enumerate(keys)}
    plans, slots = issue(role, np.asarray([index[k] for k in examples]))
    with np.load(SOURCE / role / "commands.npz", allow_pickle=False) as prior:
        reference = prior["six-hard-mean"][:len(examples)]
    if not np.array_equal(reference.view(np.uint32), plans[:, -1].view(np.uint32)) or slots.shape != (4, 6, len(NAMES)):
        raise ValueError("Same shared human anchor geometry did not reproduce the source control")
    unchanged(HOME / "engineering.json", {"real_TRAIN_frames": examples, "reference_hard_bitwise": True,
              "all_selected_slots": slots.tolist(), "same_forward": freeze["forward"]})
    local = HOME / "engineering-native"
    local.mkdir(exist_ok=True)
    v1, idm, distinct, native = score_source_commands(local, examples, plans, 1)
    unchanged(HOME / "engineering-native.json", {"native_v1": native, "observations": len(examples),
              "same_unchanged_online_numeric_assets": freeze["numeric_assets"],
              "native_IDM_per_observation_unique_trajectories": distinct,
              "all_finite": bool(np.isfinite(v1).all() and np.isfinite(idm).all())})
    print(len(examples), len(NAMES), distinct, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "smoke", "export", "source-score", "target-score", "report"))
    parser.add_argument("--split", choices=tuple(SIZES))
    args = parser.parse_args()
    if args.action in ("freeze", "smoke", "report"):
        {"freeze": prepare, "smoke": smoke, "report": report}[args.action]()
    else:
        {"export": export, "source-score": score_source, "target-score": target}[args.action](args.split)
