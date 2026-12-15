"""Run original-scorer full B/C panels after the applicable training locks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
from uuid import uuid4

import numpy as np
import torch

from features import bound_train, past_state
from fit import ARMS, TRAINED, weights_folder
from source import BACKBONES, CONTRACT, OUT, ROLES, SOURCE, TASK, TRAIN, load, read, sha

from data import load_bank
from model import CANDIDATE_METHODS, METHODS, predict
from native_score import PROTOCOLS, summarize
from train import BATCH, atomic_file, json_file, seeded_head


RESULTS = OUT / "native-v1"
LOCK = RESULTS / "confirmation-lock.json"


def panel_folder(bone, role):
    return RESULTS / role / bone


def grid_receipt(bone):
    proof = read(TRAINED / bone / "complete.json")
    if (proof["status"] != "FULL_A_BACKBONE_GRID_FROZEN" or proof["bone"] != bone
            or proof["contract_sha256"] != sha(CONTRACT)
            or set(proof["weights_sha256"]) != {f"{method}-{seed}" for method, seed in ARMS}):
        raise ValueError(f"Missing full-A grid for {bone}")
    return proof


def locked():
    proof = read(LOCK)
    if (proof["status"] != "FULL_DESIGN_FROZEN_FOR_CONFIRMATION"
            or proof["contract_sha256"] != sha(CONTRACT)
            or proof["source_sha256"] != sha(SOURCE / "complete.json")):
        raise ValueError("Full DESIGN nomination is missing or changed")
    for bone in BACKBONES:
        if (proof["design_sha256"][bone] != sha(panel_folder(bone, "design") / "complete.json")
                or proof["grids_sha256"][bone] != sha(TRAINED / bone / "complete.json")):
            raise ValueError(f"Frozen design or weights changed for {bone}")
    return proof


def read_model(bone, method, seed, grid):
    weights = weights_folder(bone, method, seed) / "weights.pt"
    digest = grid["weights_sha256"][f"{method}-{seed}"]
    if digest != sha(weights):
        raise ValueError(f"Frozen A weights changed: {weights}")
    model = seeded_head(method, seed, torch.device("cpu"))
    model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    return model.eval(), digest


def runnable_export(mapped, aux, bone, method, seed, grid, out, binding):
    proof_path = out / "complete.json"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "plans.npy"
    model, digest = read_model(bone, method, seed, grid)
    if proof_path.is_file():
        proof = read(proof_path)
        if (proof["weights_sha256"] != digest or proof["input_binding"] != binding
                or proof["plans_sha256"] != sha(path)):
            raise ValueError(f"Existing command export changed at {out}")
        return proof
    bank = load_bank() if method in CANDIDATE_METHODS else None
    commands = []
    for start in range(0, len(mapped.indices), BATCH):
        ids = np.arange(start, min(start + BATCH, len(mapped.indices)))
        features = mapped.gather(ids)
        past = torch.from_numpy(aux[ids])
        trajectories, _ = predict(method, model, features["z"], features["query"], past, bank)
        commands.append(trajectories.float().cpu().numpy())
    plans = np.concatenate(commands)
    if plans.shape != (len(mapped.indices), 8, 3) or not np.isfinite(plans).all():
        raise ValueError("Expected one finite command per verified token")
    atomic_file(path, lambda handle: np.save(handle, plans, allow_pickle=False))
    result = {"status": "FULL_CONTROL_COMMANDS_COMPLETE", "bone": bone, "method": method, "seed": seed,
              "rows": len(plans), "input_binding": binding, "weights_sha256": digest, "plans_sha256": sha(path)}
    json_file(proof_path, result)
    return result


def export_panel(bone, role, method, seed):
    torch.set_num_threads(2)
    if role == "confirm":
        locked()
    mapped, rows, _, ready_sha = bound_train(bone, role, LOCK if role == "confirm" else None)
    binding = {"source_sha256": sha(SOURCE / "complete.json"), "role": role,
               "feature_plan_sha256": mapped.plan_sha, "feature_receipt_sha256": ready_sha}
    out = panel_folder(bone, role) / "exports" / f"{method}-{seed}"
    return runnable_export(mapped, past_state(rows), bone, method, seed, grid_receipt(bone), out, binding)


def native_score(out, path, token_order, sessions, cpus):
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OPENBLAS_NUM_THREADS": "1",
                   "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}

    def protocol_scores(protocol):
        folder = out / f"full-edge-{out.parent.name}-{out.name}-{protocol}"
        if not (folder / "complete.json").is_file():
            if folder.exists():
                folder.rename(out / f"{protocol}-partial-{uuid4().hex}")
            with (out / f"{protocol}.log").open("a") as log:
                command = [sys.executable, "-B", str(TASK / "src/score_candidates.py"), "--split", "TRAIN",
                           "--protocol", protocol, "--input", str(path), "--output", str(folder),
                           "--workers", str(max(1, cpus // 2)), "--batch-size", str(len(ARMS)),
                           "--verify-per-scene", str(len(ARMS))]
                subprocess.run(command, cwd=TASK, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
        proof = read(folder / "complete.json")
        expected_cases = len(token_order) * len(ARMS)
        if (proof["input_sha256"] != sha(path) or proof["verified"] != expected_cases
                or max(proof["max_error_by_metric"].values()) >= 1e-6
                or any(sha(folder / name) != digest for name, digest in proof["files_sha256"].items())
                or not np.array_equal(load(folder / "tokens.npy"), token_order)):
            raise ValueError(f"Native full panel sanity failed for {protocol}")
        scalar = PROTOCOLS[protocol]
        metrics = load(folder / "metrics.npy")[:, :, proof["metric_names"].index(scalar)]
        return protocol, {"scores": summarize(metrics, ARMS, sessions), "metric": scalar,
                          "singleton_verifications": expected_cases, "receipt_sha256": sha(folder / "complete.json")}

    with ThreadPoolExecutor(len(PROTOCOLS)) as lanes:
        return dict(lanes.map(protocol_scores, PROTOCOLS))


def evaluate(bone, role):
    if role == "confirm":
        locked()
    mapped, rows, _, ready_sha = bound_train(bone, role, LOCK if role == "confirm" else None)
    out = panel_folder(bone, role)
    out.mkdir(parents=True, exist_ok=True)
    cpus = len(os.sched_getaffinity(0))
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2",
                   "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}

    def run_arm(arm):
        method, seed = arm
        folder = out / "exports" / f"{method}-{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "run.log").open("a") as log:
            subprocess.run([sys.executable, "-B", __file__, "export", bone, "--role", role,
                            "--method", method, "--seed", str(seed)], cwd=TASK, env=environment,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        return load(folder / "plans.npy")

    with ThreadPoolExecutor(max(1, min(cpus // 2, len(ARMS)))) as lanes:
        poses = np.stack(list(lanes.map(run_arm, ARMS)), axis=1)
    token_order = mapped.tokens
    cases = out / "candidates.npz"
    identifiers = np.tile([f"{method}-{seed}" for method, seed in ARMS], (len(rows), 1))
    arrays = {"poses": poses, "tokens": token_order, "candidate_ids": identifiers}
    if cases.exists():
        with np.load(cases, allow_pickle=False) as existing:
            if any(not np.array_equal(existing[key], value) for key, value in arrays.items()):
                raise ValueError("Existing full cases differ from frozen command exports")
    else:
        atomic_file(cases, lambda handle: np.savez(handle, **arrays))
    sessions = load(TRAIN / "session.npy")[rows].astype(str)
    if (len(rows), len(np.unique(sessions))) != ROLES[role]:
        raise ValueError("Full native roster changed")
    reports = native_score(out, cases, token_order, sessions, cpus)
    result = {"status": "FULL_EDGE_NATIVE_PANEL_COMPLETE", "role": role, "bone": bone,
              "scenes": len(rows), "recordings": len(np.unique(sessions)), "protocols": reports,
              "candidate_sha256": sha(cases), "feature_receipt_sha256": ready_sha,
              "grid_sha256": sha(TRAINED / bone / "complete.json")}
    json_file(out / "complete.json", result)
    return result


def freeze():
    designs = {}
    for bone in BACKBONES:
        panel = read(panel_folder(bone, "design") / "complete.json")
        if (panel["status"] != "FULL_EDGE_NATIVE_PANEL_COMPLETE" or panel["role"] != "design"
                or panel["grid_sha256"] != sha(TRAINED / bone / "complete.json")):
            raise ValueError(f"Missing complete B-panel receipt for {bone}")
        designs[bone] = panel
    means = [(bone, method, sum(value["scores"][method]["mean_points"]
                                for value in designs[bone]["protocols"].values()) / len(PROTOCOLS))
             for bone in BACKBONES for method in METHODS]
    winner = max(means, key=lambda x: x[2])
    result = {"status": "FULL_DESIGN_FROZEN_FOR_CONFIRMATION", "source_sha256": sha(SOURCE / "complete.json"),
              "contract_sha256": sha(CONTRACT), "grid_design_means": means,
              "main_nomination": {"bone": winner[0], "method": winner[1], "mean_points": winner[2]},
              "design_sha256": {bone: sha(panel_folder(bone, "design") / "complete.json") for bone in BACKBONES},
              "grids_sha256": {bone: sha(TRAINED / bone / "complete.json") for bone in BACKBONES}}
    if LOCK.exists():
        if json.dumps(read(LOCK), sort_keys=True) != json.dumps(result, sort_keys=True):
            raise ValueError("Existing full nomination differs")
    else:
        json_file(LOCK, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("export", "panel", "freeze"))
    parser.add_argument("bone", choices=BACKBONES, nargs="?")
    parser.add_argument("--role", choices=("design", "confirm"))
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--seed", type=int, choices=[seed for _, seed in ARMS])
    args = parser.parse_args()
    if args.phase != "freeze" and (args.bone is None or args.role is None):
        parser.error("A backbone and role are required for evaluation")
    if args.phase == "export" and (args.method is None or args.seed is None):
        parser.error("An export needs method and seed")
    result = (freeze() if args.phase == "freeze" else evaluate(args.bone, args.role)
              if args.phase == "panel" else export_panel(args.bone, args.role, args.method, args.seed))
    print(json.dumps(result, sort_keys=True), flush=True)
