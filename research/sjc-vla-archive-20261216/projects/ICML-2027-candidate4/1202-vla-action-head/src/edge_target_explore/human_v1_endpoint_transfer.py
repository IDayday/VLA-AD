"""Compare equal-strength constant and endpoint-preserving v1 commands."""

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

from anchor_explore import TASK, digest, read, unchanged, validated_score
from bc_expand import array, atomic_file, bind, mapper
from human_endpoint_actor import EndpointForward, TAPER, load_policy, tapered
from human_navhard_columns import SOURCE
from human_v2_reactive import HOME as HARD_B, HARD, score_paths
from human_v2_reactive_paired import verify_per_scene
from navhard_a_search import inputs
from navhard_selector_actor import checked
from navhard_selector_fit import intervals
from run_shared import Readout

HOME = TASK / "runtime/edge-target-explore/human-v1-endpoint-transfer"
OLD_A = TASK / "runtime/edge-target-explore/human-same-anchor-ab/selected-transfer/frozen.json"
PACKAGE = TASK / "delivery/edge-g2-ab-human"
PLAN = TASK / "research/edge-human-v1-endpoint-transfer.md"
PROGRAM = Path(__file__).resolve()
ACTOR = PROGRAM.with_name("human_endpoint_actor.py")
LOCK = HOME / "frozen.json"
ARMS = ("e10-a00", "human-v1-e10-a50-constant", "human-v1-e10-a50-endpoint")
RULES = (Readout(("v1",), .001, 0.), Readout(("v1",), .001, .5), Readout(("v2",), .004, 0.))
CANDIDATE = ARMS[2]
POLICY = HOME / "endpoint-policy.json"


def freeze():
    a = read(OLD_A)
    hard = read(HARD_B / "selection.json")["exact_roles"][HARD]
    config = {"research": bind(PLAN), "program": bind(PROGRAM), "original_endpoint_actor": bind(ACTOR),
              "shared_numeric_assets": read(PACKAGE / "shared-models.json")["numeric_assets"],
              "same_A": bind(OLD_A), "same_hard_B": bind(HARD_B / "selection.json"),
              "A_hard_commands": a["forecast"], "B_zero_commands": hard["TEST"],
              "source_populations": {role: bind(SOURCE / role / "forecasts.json") for role in ("B", "C")},
              "only_new_physical_commands": list(ARMS[1:]), "epsilon": .001, "alpha": .5,
              "endpoint_weights": TAPER.tolist(), "A_target_only_v1": True, "B_checked_only_replay_zero": True,
              "HUG_only_if_previous_narrow_fails_and_this_exact_v1_eligible": CANDIDATE}
    unchanged(LOCK, config)
    unchanged(POLICY, {"numeric_assets": config["shared_numeric_assets"], "readout": {"score_columns": ["v1"],
              "epsilon": .001, "alpha": .5, "keep_hard_endpoint": True}, "source": bind(LOCK)})
    return config


def physical_bank(actor, x, q, aux):
    a, half, b = (item.numpy() for item in actor.common.for_readouts(x, q, aux, RULES))
    fixed = tapered(a, half)
    plans = np.stack((a, half, fixed, b), axis=1)
    if not np.isfinite(plans).all() or not np.array_equal(fixed[:, -1].view(np.uint32), a[:, -1].view(np.uint32)):
        raise ValueError("The same eight timestamps must produce finite plans and identical hard endpoints")
    return plans


def fixture():
    config = freeze()
    torch.set_num_threads(1)
    actor = EndpointForward(config["shared_numeric_assets"])
    exact = load_policy(POLICY)
    path = PACKAGE.parent / "edge-g2-94-92/example-features.npz"
    previous = {k: read(checked(config[k])) for k in ("A_hard_commands", "B_zero_commands")}
    with np.load(path, allow_pickle=False) as data:
        z, q, aux = (torch.from_numpy(data[k]) for k in ("z", "query", "aux"))
        keys = data["tokens"].tolist()
        for i, token in enumerate(keys):
            f = (z[i:i + 1], q[i:i + 1], aux[i:i + 1])
            plans = physical_bank(actor, *f)[0]
            comparison = [previous["A_hard_commands"][token], exact(*f).numpy()[0], previous["B_zero_commands"][token]]
            if not np.array_equal(plans[[0, 2, 3]].view(np.uint32), np.asarray(comparison, np.float32).view(np.uint32)):
                raise ValueError("The online common backend, hard A or exact zero-interpolation B changed")
    unchanged(HOME / "engineered.json", {"real_fixture": bind(path), "real_observations": len(keys),
              "bitwise_hard_A_and_zero_B": True, "independent_live_endpoint_path_bitwise": bind(POLICY), "frozen": bind(LOCK)})


def data(pop):
    if pop == "TEST":
        return inputs(pop)
    return mapper("TRAIN"), array("TRAIN", "token").astype(str), array("TRAIN", "aux")


def chunk(pop, indices):
    torch.set_num_threads(1)
    frozen = read(LOCK)
    actor = EndpointForward(frozen["shared_numeric_assets"])
    cache, _, state = data(pop)
    result = np.empty((len(indices), len(ARMS) + 1, 8, 3), np.float32)
    for start in range(0, len(indices), 32):
        rows = indices[start:start + 32]
        features = cache.gather(rows)
        aux = torch.from_numpy(np.array(state[rows], copy=True))
        for j in range(len(rows)):
            args = features["z"][j:j + 1], features["query"][j:j + 1], aux[j:j + 1]
            result[start + j] = physical_bank(actor, *args)[0]
    return result


def export(pop):
    frozen = freeze()
    cache, tokens, _ = data(pop)
    if pop == "TEST":
        observation = tokens.tolist()
        rows = np.arange(len(tokens))
        if len(set(observation)) != 12146:
            raise ValueError("Incomplete true official NAVTEST input population")
    else:
        registered = read(checked(frozen["source_populations"][pop]))["population"]
        observation = registered["tokens"]
        if len(set(observation)) != 256:
            raise ValueError("Incomplete frozen independent source recording panel")
        positions = {t: i for i, t in enumerate(tokens)}
        rows = np.array([positions[t] for t in observation])
    sort = np.argsort(cache.coordinates[rows, 0], kind="stable")
    workers = 8
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        plans = np.concatenate(list(pool.map(partial(chunk, pop), np.array_split(rows[sort], workers))))[np.argsort(sort)]
    root = HOME / pop
    identity = {"scenes": len(observation), "frozen": bind(LOCK), "last_pose_of_taper_exact": True}
    if pop == "TEST":
        for k, column in (("A_hard_commands", 0), ("B_zero_commands", 3)):
            points = read(checked(frozen[k]))
            expected = np.array([points[t] for t in observation], dtype=np.float32)
            if not np.array_equal(plans[:, column].view(np.uint32), expected.view(np.uint32)):
                raise ValueError("The combined calculation altered an existing released rule")
        paths = {}
        for col, name in enumerate(ARMS[1:], 1):
            path = root / (name + ".json")
            unchanged(path, dict(zip(observation, plans[:, col].tolist(), strict=True)))
            paths[name] = bind(path)
        identity.update({"same_whole_population_zero_B_and_hard_A": {key: frozen[key] for key in ("A_hard_commands", "B_zero_commands")},
                         "native_new_issued_predictions": paths})
    else:
        gt = array("TRAIN", "gt")[rows]
        archive = root / "source-issued.npz"
        root.mkdir(parents=True, exist_ok=True)
        ids = np.broadcast_to(np.arange(len(ARMS)), (len(rows), len(ARMS))).copy()
        atomic_file(archive, lambda f: np.savez(f, tokens=observation, poses=plans[:, :len(ARMS)], candidate_ids=ids))
        native = root / "source-paired-input.npz"
        atomic_file(native, lambda f: np.savez(f, tokens=observation, gt=gt, plans=plans[:, :len(ARMS)],
                    recordings=array("TRAIN", "session")[rows], source_indices=rows))
        identity.update({"source_commands": bind(archive), "human_ground_truth_and_native_order": bind(native),
                         "training_visual_population": frozen["source_populations"][pop]})
    unchanged(root / "exports.json", identity)


def source_score(role):
    root = HOME / role
    exported = read(root / "exports.json")
    path = checked(exported["source_commands"])
    final = root / "native-v1"
    if not final.is_dir():
        with TemporaryDirectory(dir=root) as tmp:
            draft = Path(tmp) / "native"
            subprocess.run([sys.executable, "-Bu", "src/score_candidates.py", "--protocol", "v1", "--split", "TRAIN",
                            "--input", str(path), "--workers", "8", "--batch-size", str(len(ARMS)), "--verify-per-scene", "1",
                            "--output", str(draft)], cwd=TASK, check=True)
            draft.rename(final)
    native = final / "complete.json"
    stamp = read(native)
    raw = final / "metrics.npy"
    if (stamp["input_sha256"] != digest(path) or stamp["scenes"] != 256 or stamp["verified"] != 256
            or stamp["files_sha256"]["metrics.npy"] != digest(raw)):
        raise ValueError("The full exact source-v1 physical commands changed during evaluation")
    with np.load(checked(exported["human_ground_truth_and_native_order"]), allow_pickle=False) as f:
        tokens, logs, truth, plans = (f[k] for k in ("tokens", "recordings", "gt", "plans"))
    if not np.array_equal(tokens, np.load(final / "tokens.npy", allow_pickle=False)):
        raise ValueError("Native scores do not match the causal source input order")
    result = np.load(raw, allow_pickle=False) * 100
    score, progress = (result[..., stamp["metric_names"].index(k)] for k in ("score", "ego_progress"))
    error = np.linalg.norm(plans[..., :2] - truth[:, None, :, :2], axis=-1).mean(-1)
    adverse = np.flatnonzero((progress[:, 2] - progress[:, 0] < -2.) | (error[:, 2] - error[:, 0] > .3))
    examples = [{"token": tokens[j].item(), "logged_v1_progress_hard_constant_endpoint": progress[j].tolist(),
                 "real_human_ADE_hard_constant_endpoint_m": error[j].tolist()} for j in adverse]
    results = {arm: {"v1": float(score[:, i].mean()), "progress": float(progress[:, i].mean()),
               "v1_delta_vs_hard": intervals(score[:, i] - score[:, 0], logs),
               "progress_delta_vs_hard": intervals(progress[:, i] - progress[:, 0], logs),
               "GT_ADE_m_delta_vs_hard": intervals(error[:, i] - error[:, 0], logs),
               "GT_terminal_error_m_Q50_Q95": np.quantile(np.linalg.norm(plans[:, i, -1, :2] - truth[:, -1, :2], axis=-1), [.5, .95]).tolist()}
               for i, arm in enumerate(ARMS)}
    unchanged(root / "source-accepted.json", {"native": bind(native), "source": bind(root / "exports.json"),
              "source_recordings": len(set(logs)), "frames": len(tokens), "arm_results": results,
              "true_adverse_examples": examples, "actual_same_strength_endpoint_minus_constant_progress": intervals(progress[:, 2] - progress[:, 1], logs)})
    print(role, {name: v["v1"] for name, v in results.items()}, flush=True)


def official():
    config = freeze()
    root = HOME / "TEST"
    forecasts = read(root / "exports.json")["native_new_issued_predictions"]
    final = root / "v1"
    score_paths("TEST", "v1", final, forecasts)
    new = bind(final / "complete.json")
    old = read(checked(config["same_A"]))["NAVTEST_v1"]
    original = {"path": old["native_receipt"], "sha256": old["native_receipt_sha256"]}
    tokens, logs = (array("TEST", k).astype(str) for k in ("token", "session"))
    if (len(tokens), len(set(tokens)), len(set(logs))) != (12146, 12146, 44):
        raise ValueError("The exact v1 and driving-recording populations must match")
    metrics, paired, raw = {}, {}, {}
    fields = ("score", "ego_progress", "no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound")
    for name, receipt in ((ARMS[0], original), *((name, new) for name in ARMS[1:])):
        _, item, table, per_scene = verify_per_scene(receipt, name, "v1")
        asset = forecasts[name] if name in forecasts else config["A_hard_commands"]
        result = validated_score(checked(receipt), name, asset["sha256"], "v1")
        if not table.index.is_unique or set(table.index) != set(tokens):
            raise ValueError("V1 physical score replay lost target observation pairing")
        raw[name] = table.loc[tokens, list(fields)].to_numpy() * 100
        if not np.isclose(raw[name][:, 0].mean(), item["value"], atol=1e-8, rtol=0):
            raise ValueError("Standalone v1 evaluation did not reconstruct its official value")
        metrics[name] = {**result, "prediction": asset, "per_scene": per_scene}
    for left, right in ((ARMS[1], ARMS[0]), (ARMS[2], ARMS[0]), (ARMS[2], ARMS[1])):
        paired[left + " minus " + right] = {field: intervals(raw[left][:, col] - raw[right][:, col], logs)
                                            for col, field in enumerate(fields)}
    nomination = CANDIDATE if metrics[CANDIDATE]["value"] >= 94 else None
    unchanged(HOME / "v1-accepted.json", {"model_policy": bind(POLICY), "impacts_recordings": len(set(logs)), "scenes": len(tokens),
              "scores": metrics, "paired_against_same_cases": paired, "frozen_only_possible_HUG": nomination,
              "source_native": {role: bind(HOME / role / "source-accepted.json") for role in ("B", "C")},
              "requires_failed_real_narrow_A_before_any_new_externals": True})
    print("same actual v1 roster", {k: v["value"] for k, v in metrics.items()}, "conditional", nomination, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("fixture", "export", "source", "score"))
    cli.add_argument("--population", choices=("B", "C", "TEST"))
    args = cli.parse_args()
    if args.phase in ("export", "source"):
        {"export": export, "source": source_score}[args.phase](args.population)
    else:
        {"fixture": fixture, "score": official}[args.phase]()
