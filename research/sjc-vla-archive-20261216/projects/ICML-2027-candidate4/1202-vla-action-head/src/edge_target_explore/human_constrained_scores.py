"""Evaluate four frozen secondary-score constraints on the exact same human-BC route."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import multiprocessing
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from anchor_explore import TASK, digest, read, unchanged
from bc_expand import array, atomic_file, bind
import human_anchor_alpha as grouping
from human_constrained_actor import ConstrainedForward, ConstrainedReadout
from human_navhard_columns import SOURCE, data, score_source_commands
from human_same_anchor_study import ROOT as A_ROOT
from navhard_selector_fit import intervals

ROOT = TASK / "runtime/edge-target-explore/human-constrained-scores"
PLAN = TASK / "research/edge-human-constrained-scores.md"
LOCK = ROOT / "frozen.json"
PACKAGE = TASK / "delivery/edge-g2-ab-human"
ACTOR = Path(__file__).with_name("human_constrained_actor.py")
BASE_A = "e10-a00"
BASE_B = "proposal-ensemble-se2-mean"
ARMS = ("v1-d25", "v1-d100", "v2-d25", "v2-d100")
CONTROL = (BASE_A, BASE_B)
ORDER = (*ARMS, *CONTROL)
SIZES = {"B": 256, "C": 256, "TEST": 12146, "NAVHARD": 5912}
RULES = {f"{column}-{name}": ConstrainedReadout((column,), .001, 0., delta)
         for column in ("v1", "v2") for name, delta in (("d25", .0025), ("d100", .010))}


def prepare():
    base = read(PACKAGE / "shared-models.json")
    source = {role: bind(SOURCE / role / "forecasts.json") for role in ("B", "C")}
    members = [read(TASK / source[role]["path"])["population"] for role in ("B", "C")]
    if (any(len(x["tokens"]) != 256 or len(set(x["tokens"])) != 256 for x in members)
            or set(members[0]["sessions"]) & set(members[1]["sessions"])):
        raise ValueError("The frozen source B/C recordings changed")
    original = {k: ConstrainedReadout(tuple(base["readout"][r]["score_columns"]), base["readout"][r]["epsilon"],
                                      base["readout"][r]["alpha"], 1.)
                for k, r in zip(CONTROL, ("A", "B"), strict=True)}
    options = {k: {"score_columns": list(rule.score_columns), "epsilon": rule.epsilon, "alpha": rule.alpha,
                   "secondary_delta": rule.secondary_delta} for k, rule in {**RULES, **original}.items()}
    b = grouping.prepare()["past"][BASE_B]
    a = {"v1": bind(A_ROOT / "initial/TEST/v1/complete.json"),
         "v2": bind(A_ROOT / "selected-transfer/v2/complete.json"),
         "navhard": bind(A_ROOT / "initial/NAVHARD/navhard/complete.json")}
    config = {"plan": bind(PLAN), "action_actor": bind(ACTOR), "experiment_program": bind(Path(__file__)),
              "underlying_shared_forward": bind(PACKAGE / "run_shared.py"), "same_numeric_assets": base["numeric_assets"],
              "formal_A_B_priority_receipts": {BASE_A: a, BASE_B: b}, "source_fixed_review": source,
              "exact_rules": options, "fixed_four_target_trials": list(ARMS),
              "qualification_A": {"v1": 94., "navhard": 45., "select_first": "largest observed native navhard"}}
    unchanged(LOCK, config)
    for name in ARMS:
        unchanged(ROOT / "policies" / (name + ".json"), {"assets": base["numeric_assets"],
                                                         "readout": options[name], "protocol": bind(LOCK)})
    return config


def material(config, ids=ORDER):
    options = [config["exact_rules"][name] for name in ids]
    return tuple(ConstrainedReadout(tuple(r["score_columns"]), r["epsilon"], r["alpha"], r["secondary_delta"])
                 for r in options)


def baseline(config, arm, protocol):
    item = config["formal_A_B_priority_receipts"][arm][protocol]
    p = TASK / item["path"]
    if bind(p) != item:
        raise ValueError("A formal baseline receipt changed")
    r = read(p)
    manifest = r["predictions"][arm]
    f = Path(manifest["file"])
    if digest(f) != manifest["sha256"]:
        raise ValueError("The original actual commands changed")
    return r, f


def model_outputs(role, shard):
    torch.set_num_threads(1)
    index, _, state = data(role)
    audited = role in ("B", "C")
    settings = read(LOCK)
    actor = ConstrainedForward(settings["same_numeric_assets"], auditing=audited)
    readouts = material(settings)
    poses = np.empty((len(shard), len(ORDER), 8, 3), np.float32)
    for start in range(0, len(shard), 32):
        rows = shard[start:start+32]
        x = index.gather(rows)
        aux = torch.from_numpy(np.asarray(state[rows]).copy())
        for i in range(len(rows)):
            values = (x["z"][i:i+1], x["query"][i:i+1], aux[i:i+1])
            poses[start+i] = torch.cat(actor.for_readouts(*values, readouts)).numpy()
    counts = np.asarray(actor.audit).reshape(len(shard), 6, len(ORDER), 2) if audited else None
    return poses, counts


def export(role):
    config = prepare()
    index, available, _ = data(role)
    source = role in ("B", "C")
    if not source and not target_allowed():
        return
    population = read(SOURCE / role / "forecasts.json")["population"] if source else {"tokens": available.tolist()}
    tokens = population["tokens"]
    order = {t: i for i, t in enumerate(available)}
    ids = np.asarray([order[t] for t in tokens])
    if len(set(tokens)) != SIZES[role]:
        raise ValueError("The same actual causal requests must be emitted exactly once")
    placement = np.argsort(index.coordinates[ids, 0], kind="stable")
    shards = [ids[i] for i in np.array_split(placement, 8)]
    with ProcessPoolExecutor(max_workers=8, mp_context=multiprocessing.get_context("spawn")) as pool:
        rows = list(pool.map(partial(model_outputs, role), shards))
    back = np.argsort(placement)
    poses = np.concatenate([x[0] for x in rows])[back]
    if not np.isfinite(poses).all():
        raise ValueError("Nonfinite frozen whole candidate trajectory")
    folder = ROOT / role
    folder.mkdir(exist_ok=True, parents=True)
    files = {}
    for i, name in enumerate(ARMS):
        command = folder / (name + ".json")
        unchanged(command, dict(zip(tokens, poses[:, i].tolist(), strict=True)))
        files[name] = bind(command)
    info = {"exact_forecasts": files, "frames": len(tokens), "frozen": bind(LOCK)}
    if source:
        counts = np.concatenate([r[1] for r in rows])[back]
        pack = folder / "source-commands.npz"
        atomic_file(pack, lambda f: np.savez(f, tokens=tokens, poses=poses, counts=counts, names=ORDER))
        if counts[:, :, :len(ARMS), :].min() < 1:
            raise ValueError("Every head requires a valid constrained candidate")
        changes = np.linalg.norm(poses[:, :len(ARMS), :, :2] - poses[:, -2, None, :, :2], axis=-1).max(axis=-1)
        info.update({"source_commands": bind(pack), "recordings": population["sessions"],
                     "eligibility_summary": {n: {"secondary_min": int(counts[:, :, i, 0].min()),
                                                "secondary_median": float(np.median(counts[:, :, i, 0])),
                                                "primary_band_median": float(np.median(counts[:, :, i, 1])),
                                                "different_from_A_at_1cm": int((changes[:, i] > .01).sum())}
                                             for i, n in enumerate(ARMS)}})
    else:
        baselines = {}
        for arm in CONTROL:
            protocol = "v1" if role == "TEST" else "navhard"
            _, orig = baseline(config, arm, protocol)
            reference = read(orig)
            target = np.asarray([reference[token] for token in tokens], np.float32)
            subject = poses[:, ORDER.index(arm)]
            if not np.array_equal(target.view(np.uint32), subject.view(np.uint32)):
                raise ValueError("Released A or B must be reproduced bitwise with a vacuous secondary constraint")
            baselines[arm] = {"exact_issued": bind(orig), "pose_bytes_sha256": hashlib.sha256(subject.tobytes()).hexdigest(),
                              "bitwise_identical": True}
        info["unrestricted_A_and_B"] = baselines
    unchanged(folder / "export.json", info)
    print(role, len(tokens), flush=True)


def replay_source(role):
    root = ROOT / role
    export_info = read(root / "export.json")
    data = TASK / export_info["source_commands"]["path"]
    if bind(data) != export_info["source_commands"]:
        raise ValueError("The frozen source physical trajectories changed")
    with np.load(data, allow_pickle=False) as f:
        tokens = f["tokens"].tolist()
        poses = f["poses"]
    v1, idm, unique, receipt = score_source_commands(root, tokens, poses, workers=6)
    recordings = np.asarray(export_info["recordings"])
    result = {}
    for i, name in enumerate(ORDER):
        result[name] = {"v1": float(v1[:, i].mean()), "short_reactive_IDM_noEC": float(idm[:, i].mean()),
                        "v1_minus_A": intervals(v1[:, i] - v1[:, -2], recordings),
                        "IDM_minus_A": intervals(idm[:, i] - idm[:, -2], recordings),
                        "IDM_minus_B": intervals(idm[:, i] - idm[:, -1], recordings)}
    unchanged(root / "accepted.json", {"real_source_coverage": len(tokens), "recordings": len(set(recordings)),
              "actual_scores": result, "native_details": receipt, "distinct_actions": sum(unique),
              "exact_source_forecasts": bind(root / "export.json")})
    print(role, result, flush=True)


def target_allowed():
    proof = {s: bind(ROOT / s / "accepted.json") for s in ("B", "C")}
    changes = {s: read(ROOT / s / "export.json")["eligibility_summary"] for s in proof}
    deploy = any(item["different_from_A_at_1cm"] > 0 for r in changes.values() for item in r.values())
    unchanged(ROOT / "source-decision.json", {"source_native": proof, "observed_source_difference": changes,
              "continue_full_targets": deploy, "all_four_frozen_rules_if_continue": True})
    return deploy


def native(protocol):
    if not target_allowed():
        return
    role = "NAVHARD" if protocol == "navhard" else "TEST"
    home = ROOT / role
    bank = read(home / "export.json")
    destination = home / protocol
    if destination.is_dir():
        return
    with TemporaryDirectory(dir=home) as tmp:
        output = Path(tmp) / "native"
        command = [sys.executable, "-Bu", "src/score_policies.py", "--split", role, "--protocol", protocol,
                   "--workers", "17", "--verify-scenes", "16", "--output", str(output)]
        for name, signed in bank["exact_forecasts"].items():
            f = TASK / signed["path"]
            if bind(f) != signed:
                raise ValueError("Actual constrained whole command changed")
            command += ["--predictions", f"{name}={f}"]
        subprocess.run(command, check=True, cwd=TASK)
        output.rename(destination)


def compare():
    if not target_allowed():
        unchanged(ROOT / "accepted.json", {"source": bind(ROOT / "source-decision.json"), "no_material_source_activity": True})
        return
    config = read(LOCK)
    tokens = array("TEST", "token").astype(str)
    logs = array("TEST", "session").astype(str)
    if len(set(logs)) != 44 or len(tokens) != 12146:
        raise ValueError("Actual recorded NAVTEST groups changed")
    report = {name: {} for name in ORDER}
    comparison = {}
    native_navhard = {}
    for protocol in ("v1", "v2", "navhard"):
        split = "NAVHARD" if protocol == "navhard" else "TEST"
        scope = ROOT / split
        new = scope / protocol / "complete.json"
        inputs = read(scope / "export.json")["exact_forecasts"]
        metrics = {}
        for name in ORDER:
            if name in CONTROL:
                original = config["formal_A_B_priority_receipts"][name][protocol]
                path = TASK / original["path"]
                receipt, forecast = baseline(config, name, protocol)
            else:
                path, receipt = new, read(new)
                forecast = TASK / inputs[name]["path"]
                if bind(forecast) != inputs[name]:
                    raise ValueError("Target physical output was different from the frozen command")
            if (receipt["protocol"] != protocol or receipt["scenes"] != SIZES[split] or not receipt["full_split_covered"]
                    or receipt["predictions"][name]["sha256"] != digest(forecast)):
                raise ValueError("The native protocol did not evaluate the full exact command roster")
            item = receipt["models"][name]
            if (protocol == "v2" and item["metric_counts"]["two_frame_extended_comfort"] != 10040) or (
                    protocol == "navhard" and receipt["groups"] != 225):
                raise ValueError("Wrong original native comfort or two-stage grouping")
            cells = path.parent / name / "per-scene.csv.gz"
            if item["files_sha256"][cells.name] != digest(cells):
                raise ValueError("Native per-request matrix changed")
            report[name][protocol] = {k: item[k] for k in ("value", "stage1", "stage2") if k in item}
            report[name][protocol].update({"native": bind(path), "whole_motion": bind(forecast), "per_request": bind(cells)})
            if protocol == "navhard":
                native_navhard[name] = path
                continue
            series = pd.read_csv(cells, dtype={"token": str}).set_index("token")
            if not series.index.is_unique or set(series.index) != set(tokens):
                raise ValueError("NAVTEST official result no longer shares exact observation inventory")
            values = series.loc[tokens, "score"].to_numpy() * 100
            if not np.isclose(values.mean(), item["value"], atol=1e-8, rtol=0):
                raise ValueError("The aggregation does not reproduce the official NAVTEST value")
            metrics[name] = values
        if protocol != "navhard":
            comparison[protocol] = {arm: {base: intervals(metrics[arm]-metrics[base], logs) for base in CONTROL}
                                    for arm in ARMS}
    grouping.MIDDLE = ARMS
    grouping.ENDPOINTS = CONTROL
    comparison["navhard"] = grouping.paired_navhard(native_navhard)
    for name, r in report.items():
        if r["v1"]["whole_motion"] != r["v2"]["whole_motion"]:
            raise ValueError("Two reported NAVTEST protocols must use one same signed physical prediction")
    eligible = [arm for arm in ARMS if report[arm]["v1"]["value"] >= 94 and report[arm]["navhard"]["value"] >= 45]
    selected = max(eligible, key=lambda arm: (report[arm]["navhard"]["value"], report[arm]["v1"]["value"])) if eligible else None
    unchanged(ROOT / "accepted.json", {"source": bind(ROOT / "source-decision.json"), "registered": bind(LOCK),
              "whole_actual_native": report, "fully_scored_new_configurations": len(ARMS), "paired_intervals": comparison,
              "A_eligible": eligible, "A_proposed": selected,
              "known_A_B_preserved_until_same_actor_external_confirmation": True})
    print(selected, {name: [res[k]["value"] for k in ("v1", "v2", "navhard")] for name,res in report.items()}, flush=True)


def smoke():
    config = prepare()
    fixture = PACKAGE.parent / "edge-g2-94-92/example-features.npz"
    torch.set_num_threads(1)
    actor = ConstrainedForward(config["same_numeric_assets"], auditing=True)
    originals = {k: read(baseline(config, k, "v1")[1]) for k in CONTROL}
    with np.load(fixture, allow_pickle=False) as f:
        z, query, aux = [torch.from_numpy(f[n]) for n in ("z", "query", "aux")]
        names = f["tokens"].tolist()
        stamps = []
        for i, token in enumerate(names):
            commands = actor.for_readouts(z[i:i+1], query[i:i+1], aux[i:i+1], material(config))
            for pos, name in enumerate(CONTROL, len(ARMS)):
                expected = np.asarray(originals[name][token], np.float32)
                if not np.array_equal(commands[pos].numpy()[0].view(np.uint32), expected.view(np.uint32)):
                    raise ValueError("Vacuous new constraint changed an existing real A or B")
            stamps.append(hashlib.sha256(torch.cat(commands).numpy().tobytes()).hexdigest())
    counts = np.asarray(actor.audit).reshape(len(names), 6, len(ORDER), 2)
    if counts[:, :, :len(ARMS), :].min() < 1 or counts[:, :, :len(ARMS), 0].min() >= 64:
        raise ValueError("The true engineering cases did not exercise a real secondary constraint")
    frozen_wod = read(PACKAGE / "evidence.json")
    refs = (frozen_wod["A"]["WOD"]["native"], frozen_wod["B"]["actual_reused_historical_native"]["WOD"]["receipt"])
    wod_truth = {}
    for arm, item in zip(CONTROL, refs, strict=True):
        p = TASK / item["path"]
        if digest(p) != item["sha256"]:
            raise ValueError("Previously accepted A/B Waymo scores changed")
        issued = read(p)["predictions"]
        forecast = TASK / issued["path"]
        if digest(forecast) != issued["sha256"]:
            raise ValueError("Previously accepted A/B Waymo commands changed")
        fod = read(forecast)
        wod_truth[arm] = fod["trajectories"]
        observation = fod["paired_feature_manifest"]
        if digest(Path(observation["path"])) != observation["sha256"]:
            raise ValueError("Frozen true Waymo G2 features changed")
    pairs = sorted(wod_truth[BASE_A])[::61][:8]
    feature = read(Path(observation["path"]))["frames"]
    for key in pairs:
        with np.load(feature[key]["feature"]["path"], allow_pickle=False) as f:
            inputs = tuple(torch.from_numpy(f[n])[None] for n in ("z", "query", "aux"))
        multi = actor.for_readouts(*inputs, material(config, CONTROL))
        for role, command in zip(CONTROL, multi, strict=True):
            expected = np.asarray(wod_truth[role][key], np.float32)
            if not np.array_equal(command.numpy()[0].view(np.uint32), expected.view(np.uint32)):
                raise ValueError("The new unrestricted A/B interface did not reproduce true Waymo real commands")
    unchanged(ROOT / "engineering.json", {"actual_NAVTEST_fixture": bind(fixture), "A_B_NAVTEST_bitwise": len(names),
              "A_B_WOD_bitwise": len(pairs), "issued_command_fingerprints": stamps, "minimum_secondary_set": int(counts[:, :, :len(ARMS), 0].min()),
              "minimum_main_near_set": int(counts[:, :, :len(ARMS), 1].min())})
    print(len(names), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "smoke", "export", "source", "gate", "native", "report"))
    parser.add_argument("--role", choices=tuple(SIZES))
    parser.add_argument("--protocol", choices=("v1", "v2", "navhard"))
    args = parser.parse_args()
    if args.action in ("prepare", "smoke", "gate", "report"):
        {"prepare": prepare, "smoke": smoke, "gate": target_allowed, "report": compare}[args.action]()
    elif args.action == "native":
        native(args.protocol)
    else:
        {"export": export, "source": replay_source}[args.action](args.role)
