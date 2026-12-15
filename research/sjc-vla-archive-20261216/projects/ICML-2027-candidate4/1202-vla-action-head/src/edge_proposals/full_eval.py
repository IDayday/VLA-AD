"""Score the fixed World4Scorer students without changing the deployed proposal readout."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from full_fit import BONES, CONTRACT, OUT, POINTS, POINT_SEEDS, ROOT, create_model, deployed, trained
from benchmark import EXPECTED, bind_observations, output_folder as observation_folder, source_corpus
from evaluate import panel_folder as control_panel
from features import MappedFeatures, bound_train, past_state
from source import ROLES, SOURCE, TASK, TRAIN, load, read, sha
from train import atomic_file, json_file


RESULTS = OUT / "evaluation-v1"
LOCK = RESULTS / "confirmation-lock.json"
METHODS = (*POINTS, "winner", "set-teacher", "set-native")
PROTOCOLS = {"v1": "score", "v2": "score_no_ec"}


def published_grid(bone):
    found = {}
    directory = OUT / "trained" / bone
    for family in ("point", "sets"):
        file = directory / f"{family}-complete.json"
        proof = read(file)
        if (proof["status"] != "FULL_WORLD_GRID_FROZEN" or proof["bone"] != bone or proof["family"] != family
                or proof["contract_sha256"] != sha(CONTRACT) or proof["devices_used"] != len(proof["weights"])):
            raise ValueError(f"World4Scorer grid receipt is not usable: {file}")
        for key, digest in proof["weights"].items():
            method, seed = key.rsplit("-", 1)
            arm = method, int(seed)
            receipt = read(trained(bone, *arm) / "complete.json")
            ident = receipt["identity"]
            if (method in POINTS) != (family == "point") or method not in METHODS or arm in found:
                raise ValueError(f"Unexpected method in {file}: {arm}")
            if (receipt["status"] != "FULL_A_WORLD_STUDENT_FROZEN" or receipt["weights_sha256"] != digest
                    or ident["backbone"] != bone or ident["method"] != method or ident["seed"] != arm[1]
                    or ident["rows"] != 72075 or ident["contract_sha256"] != sha(CONTRACT)
                    or ident["steps"] != (27036 if family == "point" else 13524)):
                raise ValueError(f"Incomplete frozen World4Scorer run {bone}/{key}")
            found[arm] = digest
    if not {(method, seed) for method in POINTS for seed in POINT_SEEDS}.issubset(found):
        raise ValueError(f"Incomplete full point grid {bone}")
    return dict(sorted(found.items(), key=lambda item: (METHODS.index(item[0][0]), item[0][1])))


def load_head(method, weights, expected_sha):
    if sha(weights) != expected_sha:
        raise ValueError(f"Frozen weights changed: {weights}")
    state = torch.load(weights, weights_only=True, map_location="cpu")
    templates = None if method in POINTS else state["motion_templates"]
    model = create_model(method, templates)
    model.load_state_dict(state, strict=True)
    return model.eval()


def commands(model, method, mapped, past, chunk=32):
    plans = []
    for start in range(0, len(past), chunk):
        rows = np.arange(start, min(start + chunk, len(past)))
        view = mapped.gather(rows)
        aux = torch.from_numpy(past[rows])
        prediction = deployed(model, method, view["z"], view["query"], aux)
        plans.append(prediction.float().cpu().numpy())
    output = np.concatenate(plans)
    if output.shape != (len(past), 8, 3) or not np.isfinite(output).all():
        raise ValueError("World4Scorer-student deployment must return one finite eight-pose command per token")
    return output


def verify_lock():
    decision = read(LOCK)
    if (decision["status"] != "FULL_DESIGN_FROZEN_FOR_CONFIRMATION" or decision["scope"] != "world4scorer"
            or decision["contract_sha256"] != sha(CONTRACT) or decision["source_sha256"] != sha(SOURCE / "complete.json")):
        raise ValueError("Use the World4Scorer internal DESIGN nomination before C or external evaluation")
    for bone in BONES:
        if decision["design_sha256"][bone] != sha(RESULTS / "design" / bone / "complete.json"):
            raise ValueError("The frozen World4Scorer DESIGN result changed")
    return decision


def evaluation_arms(bone, role):
    grid = published_grid(bone)
    if role == "design":
        return grid
    freeze = verify_lock()
    chosen = freeze["nomination"]
    if bone != chosen["bone"]:
        raise ValueError("Only the design-nominated backbone and method enter this panel")
    filtered = {arm: digest for arm, digest in grid.items() if arm[0] == chosen["method"]}
    if {key: value for (_, key), value in filtered.items()} != {int(k): v for k, v in chosen["weights_by_seed"].items()}:
        raise ValueError("The design-nominated weight checksums changed")
    return filtered


def external_observation(bone, split):
    folder = observation_folder(bone, split)
    proof = read(folder / "input-binding.json")
    raw = source_corpus(split)
    identity = proof["identity"]
    if (identity["bone"] != bone or identity["split"] != split or identity["rows"] != EXPECTED[split]
            or sha(Path(identity["plan"])) != identity["plan_sha256"]
            or sha(raw / "aux.npy") != identity["past_aux_sha256"]
            or sha(raw / "index.npy") != identity["index_sha256"]
            or sha(raw / "token.npy") != identity["token_sha256"]
            or sha(folder / "positions.npy") != proof["positions_sha256"]):
        raise ValueError("Frozen external feature binding changed")
    plan = read(Path(identity["plan"]))
    mapped = MappedFeatures(identity["features"], plan["chunks"], load(folder / "positions.npy"),
                            load(raw / "token.npy").astype(str), load(raw / "index.npy"), identity["plan_sha256"])
    return mapped, np.array(load(raw / "aux.npy"), copy=True), sha(folder / "input-binding.json")


def export(bone, role, method, seed):
    torch.set_num_threads(2)
    digest = evaluation_arms(bone, role)[(method, seed)]
    if role in ROLES:
        mapped, rows, _, feature_sha = bound_train(bone, role, LOCK if role == "confirm" else None)
        past = past_state(rows)
    else:
        mapped, past, feature_sha = external_observation(bone, role)
    folder = RESULTS / role / bone / "exports" / f"{method}-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    path, receipt = folder / "plans.npy", folder / "complete.json"
    if receipt.exists():
        existing = read(receipt)
        if (existing["weights_sha256"] != digest or existing["feature_binding_sha256"] != feature_sha
                or existing["plans_sha256"] != sha(path)):
            raise ValueError("Existing World4Scorer-student command export differs")
        return existing
    model = load_head(method, trained(bone, method, seed) / "weights.pt", digest)
    plans = commands(model, method, mapped, past)
    atomic_file(path, lambda file: np.save(file, plans, allow_pickle=False))
    external = None
    if role not in ROLES:
        external = folder / "official.json"
        json_file(external, dict(zip(mapped.tokens.tolist(), plans.tolist(), strict=True)))
    result = {"status": "WORLD_FULL_DEPLOYED_SINGLE_COMMAND_COMPLETE", "method": method, "seed": seed,
              "rows": len(plans), "weights_sha256": digest, "feature_binding_sha256": feature_sha,
              "plans_sha256": sha(path), "official_sha256": sha(external) if external else None}
    json_file(receipt, result)
    return result


def run_exports(bone, role, cpu_count):
    arms = evaluation_arms(bone, role)
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2",
                   "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}

    def run(arm):
        method, seed = arm
        folder = RESULTS / role / bone / "exports" / f"{method}-{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "run.log").open("a") as log:
            subprocess.run([sys.executable, "-B", __file__, "export", bone, "--role", role,
                            "--method", method, "--seed", str(seed)],
                           env=environment, cwd=TASK, stdout=log, stderr=subprocess.STDOUT, check=True)
        readback = read(folder / "complete.json")
        if readback["weights_sha256"] != arms[arm] or readback["plans_sha256"] != sha(folder / "plans.npy"):
            raise ValueError(f"Unverified frozen command export for {arm}")
        return arm, folder

    with ThreadPoolExecutor(max(1, min(len(arms), cpu_count // 2))) as lanes:
        return dict(lanes.map(run, arms))


def subscore(path, folder, token_order, protocol, workers, model_count):
    if not (folder / "complete.json").exists():
        if folder.exists():
            folder.rename(folder.with_name(f"{folder.name}-partial-{uuid4().hex}"))
        with (folder.parent / f"{protocol}.log").open("a") as log:
            subprocess.run([sys.executable, "-B", str(TASK / "src/score_candidates.py"), "--split", "TRAIN",
                            "--protocol", protocol, "--input", str(path), "--output", str(folder),
                            "--workers", str(workers), "--batch-size", str(model_count),
                            "--verify-per-scene", str(model_count)], cwd=TASK, stdout=log, stderr=subprocess.STDOUT,
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
                           check=True)
    p = read(folder / "complete.json")
    if (p["protocol"] != protocol or p["split"] != "TRAIN" or p["input_sha256"] != sha(path)
            or p["verified"] != len(token_order) * model_count or max(p["max_error_by_metric"].values()) >= 1e-6
            or any(sha(folder / key) != v for key, v in p["files_sha256"].items())
            or not np.array_equal(token_order, load(folder / "tokens.npy"))):
        raise ValueError("World4Scorer native per-scene results did not verify")
    return load(folder / "metrics.npy")[:, :, p["metric_names"].index(PROTOCOLS[protocol])]


def controls(bone, role, protocol, tokens):
    parent = control_panel(bone, role)
    result = read(parent / "complete.json")
    directory = parent / f"full-edge-{role}-{bone}-{protocol}"
    receipt = read(directory / "complete.json")
    if (result["role"] != role or result["bone"] != bone or result["status"] != "FULL_EDGE_NATIVE_PANEL_COMPLETE"
            or result["protocols"][protocol]["receipt_sha256"] != sha(directory / "complete.json")
            or not np.array_equal(load(directory / "tokens.npy"), tokens)):
        raise ValueError("Same-roster BC and DrivoR native controls are missing or changed")
    names = load(directory / "candidate_ids.npy")[0].tolist()
    values = load(directory / "metrics.npy")[:, :, receipt["metric_names"].index(PROTOCOLS[protocol])]
    return {label: {seed: values[:, names.index(f"{label}-{seed}")] for seed in POINT_SEEDS}
            for label in ("bc", "drivor-v1")}


def summary(arms, values, baseline, sessions):
    groups, ix = np.unique(sessions, return_inverse=True)
    draws = np.random.default_rng(270994).multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=10000)
    denominators = draws @ np.bincount(ix)
    result = {}
    for method in METHODS:
        by_seed = {seed: values[:, i] for i, (name, seed) in enumerate(arms) if name == method}
        if not by_seed:
            continue
        row = {"mean_points": float(np.stack(list(by_seed.values())).mean() * 100),
               "seed_points": {seed: float(score.mean() * 100) for seed, score in by_seed.items()}}
        for label, controls_by_seed in baseline.items():
            available = set(by_seed).issubset(controls_by_seed)
            if available:
                difference = np.stack([score - controls_by_seed[seed] for seed, score in by_seed.items()]).mean(0)
            else:
                difference = (np.stack(list(by_seed.values())).mean(0)
                              - np.stack(list(controls_by_seed.values())).mean(0))
            sample = draws @ np.bincount(ix, weights=difference) * 100 / denominators
            row[label] = {"delta_points": float(difference.mean() * 100), "recording_bootstrap95": np.quantile(sample, [.025, .975]).tolist(),
                          "matched_training_seeds": available}
        result[method] = row
    return result


def panel(bone, role):
    root = RESULTS / role / bone
    mapped, rows, _, _ = bound_train(bone, role, LOCK if role == "confirm" else None)
    cpus = len(os.sched_getaffinity(0))
    exports = run_exports(bone, role, cpus)
    arms = list(exports)
    tokens = mapped.tokens
    sessions = load(TRAIN / "session.npy")[rows].astype(str)
    cases = root / "candidates.npz"
    arrays = {"tokens": tokens, "poses": np.stack([load(p / "plans.npy") for p in exports.values()], axis=1),
              "candidate_ids": np.tile([f"{m}-{s}" for m,s in arms], (len(tokens), 1))}
    if cases.exists():
        with np.load(cases, allow_pickle=False) as data:
            if any(not np.array_equal(data[key], value) for key, value in arrays.items()):
                raise ValueError("Scoring input differs from frozen single-command exports")
    else:
        atomic_file(cases, lambda handle: np.savez(handle, **arrays))

    def score(protocol):
        folder = root / f"world4s-full-{role}-{bone}-{protocol}"
        v = subscore(cases, folder, tokens, protocol, max(1, cpus // 2), len(arms))
        baseline = controls(bone, role, protocol, tokens)
        return protocol, {"official_sha256": sha(folder / "complete.json"),
                          "control_sha256": sha(control_panel(bone, role) / "complete.json"),
                          "scores": summary(arms, v, baseline, sessions), "singleton_verified": len(tokens) * len(arms)}

    with ThreadPoolExecutor(2) as lanes:
        metrics = dict(lanes.map(score, PROTOCOLS))
    result = {"status": "FULL_WORLD4S_NATIVE_PANEL_COMPLETE", "bone": bone, "role": role,
              "scenes": len(tokens), "recordings": len(np.unique(sessions)), "protocols": metrics,
              "cases_sha256": sha(cases)}
    json_file(root / "complete.json", result)
    return result


def freeze():
    results = {}
    for bone in BONES:
        path = RESULTS / "design" / bone / "complete.json"
        current = read(path)
        if (current["status"] != "FULL_WORLD4S_NATIVE_PANEL_COMPLETE" or current["bone"] != bone
                or current["role"] != "design" or (current["scenes"], current["recordings"]) != ROLES["design"]):
            raise ValueError(f"Missing complete DESIGN for {bone}")
        results[bone] = current
    candidates = [(bone, method, sum(v["scores"][method]["mean_points"]
                                     for v in results[bone]["protocols"].values()) / len(PROTOCOLS))
                  for bone in BONES for method in METHODS if method in results[bone]["protocols"]["v1"]["scores"]]
    bone, method, mean = max(candidates, key=lambda candidate: candidate[2])
    weights = {seed: digest for (m, seed), digest in published_grid(bone).items() if m == method}
    result = {"status": "FULL_DESIGN_FROZEN_FOR_CONFIRMATION", "scope": "world4scorer",
              "nomination": {"bone": bone, "method": method, "mean_points": mean,
                             "weights_by_seed": weights, "representative_seed": min(weights)},
              "contract_sha256": sha(CONTRACT), "source_sha256": sha(SOURCE / "complete.json"),
              "design_sha256": {bone: sha(RESULTS / "design" / bone / "complete.json") for bone in BONES}}
    if LOCK.exists():
        if json.dumps(read(LOCK), sort_keys=True) != json.dumps(result, sort_keys=True):
            raise ValueError("Existing World4Scorer nomination differs")
    else:
        json_file(LOCK, result)
    return result


def benchmark(bone, split, features, plan):
    decision = verify_lock()
    if bone != decision["nomination"]["bone"]:
        raise ValueError("Only the frozen nominated World4Scorer model enters the external benchmark")
    bind_observations(bone, split, features, plan, verify_freeze=verify_lock)
    cpus = len(os.sched_getaffinity(0))
    exports = run_exports(bone, split, cpus)
    submissions = {}
    for (method, seed), folder in exports.items():
        file = folder / "official.json"
        r = read(folder / "complete.json")
        if r["official_sha256"] != sha(file) or r["rows"] != EXPECTED[split]:
            raise ValueError("External World4Scorer submission lost coverage")
        submissions[f"{method}-{seed}"] = file
    root = RESULTS / split / bone
    protocols = ("v1", "v2") if split == "TEST" else ("navhard",)
    args = [entry for name, file in submissions.items() for entry in ("--predictions", f"{name}={file}")]
    results = {}
    for protocol in protocols:
        directory = root / f"world4s-full-{bone}-{split.lower()}-{protocol}"
        if not (directory / "complete.json").exists():
            if directory.exists():
                directory.rename(root / f"{protocol}-partial-{uuid4().hex}")
            with (root / f"{protocol}.log").open("a") as log:
                command = [sys.executable, "-B", str(TASK / "src/score_policies.py"), "--protocol", protocol,
                           "--split", split, "--workers", str(cpus), "--output", str(directory), *args]
                subprocess.run(command, cwd=TASK, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
                                                       "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        receipt = read(directory / "complete.json")
        if (receipt["protocol"] != protocol or receipt["split"] != split or receipt["status"] != "complete"
                or receipt["scenes"] != EXPECTED[split] or not receipt["full_split_covered"]
                or (split == "NAVHARD" and receipt["groups"] != 225)
                or set(receipt["models"]) != set(submissions)
                or any(receipt["predictions"][name]["sha256"] != sha(file) for name, file in submissions.items())):
            raise ValueError("Incorrect official World4Scorer-student benchmark membership")
        results[protocol] = {"metrics": receipt["models"], "receipt_sha256": sha(directory / "complete.json")}
    result = {"status": "WORLD4S_FROZEN_EXTERNAL_NATIVE_COMPLETE", "bone": bone, "split": split,
              "nomination": decision["nomination"], "receipts": results}
    json_file(root / "complete.json", result)
    return result


def smoke():
    torch.set_num_threads(2)
    bone = "release"
    mapped, rows, _, _ = bound_train(bone, "fit")
    selected = np.array([0, 197, 1234])
    small = MappedFeatures(mapped.root, mapped.chunks, mapped.coordinates[selected], mapped.tokens[selected],
                           mapped.indices[selected], mapped.plan_sha)
    past = past_state(rows[selected])
    pilot = ROOT / "pilot-grid" / bone
    model_paths = {"point-v1": pilot / "single-world-271011/weights.pt",
                   "set-teacher": pilot / "set-teacher-271011/weights.pt"}
    outputs = []
    for method, path in model_paths.items():
        model = load_head(method, path, sha(path))
        output = commands(model, method, small, past)
        batch = small.gather(np.arange(len(selected)))
        aux = torch.from_numpy(past)
        with torch.inference_mode():
            raw = model(batch["z"], batch["query"], aux)
            if method not in POINTS:
                proposals, logits = raw
                indices = logits.sigmoid().mean(-1).argmax(1)
                raw = proposals[torch.arange(len(aux)), indices]
        np.testing.assert_array_equal(raw.float().numpy(), output)
        outputs.append(output)
    out = RESULTS / "smoke-v1"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "candidates.npz"
    arrays = {"tokens": small.tokens, "candidate_ids": np.tile(list(model_paths), (len(selected), 1)),
              "poses": np.stack(outputs, axis=1)}
    if not path.exists():
        atomic_file(path, lambda stream: np.savez(stream, **arrays))
    else:
        with np.load(path, allow_pickle=False) as existing:
            if any(not np.array_equal(existing[key], value) for key, value in arrays.items()):
                raise ValueError("Engineering command bytes differ")
    for protocol in PROTOCOLS:
        subscore(path, out / f"world4s-full-smoke-{protocol}", small.tokens, protocol, 1, len(model_paths))
    result = {"status": "WORLD4S_FULL_EVALUATION_REAL_TRAIN_ENGINEERING_COMPLETE", "rows": len(selected),
              "stage": "engineering-only", "pilot_weights_sha256": {name: sha(p) for name, p in model_paths.items()},
              "deployed_readout_bitwise": True, "singleton_verifications_per_protocol": len(selected) * len(model_paths),
              "plans_sha256": sha(path)}
    json_file(out / "complete.json", result)
    return result


def load_policy(checkpoint, device):
    """HUGSIM-compatible callable using the identical host-FP32 deployed readout."""
    path = Path(checkpoint)
    proof = read(path.with_name("complete.json"))
    method = proof["identity"]["method"]
    model = load_head(method, path, proof["weights_sha256"])

    def policy(z, query, aux):
        return deployed(model, method, z.cpu(), query.cpu(), aux.cpu())

    return policy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "panel", "export", "freeze", "benchmark"))
    parser.add_argument("bone", choices=BONES, nargs="?")
    parser.add_argument("--role", choices=("design", "confirm", "TEST", "NAVHARD"))
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    if args.phase == "smoke":
        result = smoke()
    elif args.phase == "freeze":
        result = freeze()
    elif args.phase == "panel" and args.bone and args.role in ("design", "confirm"):
        result = panel(args.bone, args.role)
    elif args.phase == "export" and args.bone and args.role and args.method and args.seed:
        result = export(args.bone, args.role, args.method, args.seed)
    elif args.phase == "benchmark" and args.bone and args.role in EXPECTED and args.features and args.plan:
        result = benchmark(args.bone, args.role, args.features, args.plan)
    else:
        parser.error("Supply a backbone and phase-specific role, arm, or validated observations")
    print(json.dumps(result, sort_keys=True), flush=True)
