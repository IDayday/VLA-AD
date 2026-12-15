"""Freeze and re-score actual TUNE trajectories and their four geometric projections."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import re
from time import monotonic
from uuid import uuid4

import numpy as np
import torch

from alpasim_contract import digest, read, write
from clean_actor_data import MENU, cohort
from features_data import NAVSIM_INDEX, TASK
from offgrid_certificate import embed_actor, offgrid_path
import score_candidates
import score_navsim as native
from score_pack import DRIVESUPRIM_VOCAB_SHA256


BANKS = ("actual", "clean64", "clean256", "public2048", "public8192")
PUBLIC_SEED = 270643
DISTANCE_TIE_SQUARED = 1e-12
DEFAULT_MODELS = tuple((name, TASK / "runs/raw-mechanism-v1" / name / "TUNE-plans.json")
                       for name in ("ordinary-s1", "reversal-s1", "sham-s1"))


def save(path, values):
    with path.open("xb") as out:
        np.savez(out, **values)


def verified(path, expected):
    signature = digest(path)
    if signature != expected:
        raise ValueError(f"Unexpected frozen source: {path}")
    return signature


def load_tune():
    plan = read(MENU / "complete.json")
    index = read(NAVSIM_INDEX)
    given = cohort("TUNE", index, plan)
    path = MENU / "TUNE.npz"
    with np.load(path, allow_pickle=False) as archive:
        ids, origins = archive["candidate_ids"], archive["menu_origin"]
    if (ids.shape != (512, 64) or np.any(ids < 0) or np.any(ids >= 256)
            or any(len(set(row)) != 64 for row in ids) or not set(np.unique(origins)) <= {0, 1, 4}):
        raise ValueError("Unexpected TUNE64 candidate source")
    for shard_info in plan["score_shards"]["TUNE"]:
        shard = MENU / shard_info["name"]
        verified(shard, plan["files_sha256"][shard.name])
        rows = slice(shard_info["row_start"], shard_info["row_stop"])
        with np.load(shard, allow_pickle=False) as source:
            if not np.array_equal(source["candidate_ids"], ids[rows]) or not np.array_equal(source["tokens"], given["tokens"][rows]):
                raise ValueError("TUNE64 score-shard identity changed")
    bank_file = MENU / "BANK.npz"
    signature = verified(bank_file, plan["files_sha256"][bank_file.name])
    with np.load(bank_file, allow_pickle=False) as archive:
        bank = archive["poses"]
        train_ids = set(index["indices"]["TRAIN"])
        representatives, members = archive["expert_indices"], archive["fit_indices"]
        if (bank.shape != (256, 8, 3) or archive["interval"].item() != .5
                or not set(representatives).issubset(members) or not set(members).issubset(train_ids)):
            raise ValueError("Expected the TRAIN-only physical vocabulary")
    allowed = {index["rows"][row]["token"] for row in index["indices"]["TUNE"]}
    return given, ids, bank, allowed, {"menu_plan_sha256": digest(MENU / "complete.json"),
            "tune_manifest_sha256": digest(path), "clean_bank_sha256": signature}


def model_spec(items, tokens, tune_tokens):
    models = []
    for item in items or [f"{name}={path}" for name, path in DEFAULT_MODELS]:
        name, _, location = item.partition("=")
        if re.fullmatch(r"[A-Za-z0-9_-]{1,80}", name) is None or not location or name in {unit[0] for unit in models}:
            raise ValueError("Expected a unique --model NAME=TUNE-plans.json")
        path = Path(location).resolve(strict=True)
        if not path.is_relative_to(TASK) or not path.name.lower().startswith("tune") or path.suffix != ".json":
            raise ValueError("Model inputs must be explicitly named TUNE JSON artifacts from the current task")
        source = json.loads(path.read_bytes(), object_pairs_hook=native.unique_object)
        if not isinstance(source, dict) or set(source) - tune_tokens or set(tokens) - source.keys():
            raise ValueError(f"Prediction coverage is inconsistent with the bound TUNE population: {path}")
        plans = np.asarray([source[token] for token in tokens], dtype=np.float64)
        if plans.shape != (len(tokens), 8, 3) or not np.isfinite(plans).all():
            raise ValueError(f"Expected finite exact [8,3] continuous poses: {path}")
        models.append((name, plans, {"path": str(path), "sha256": digest(path), "source_rows": len(source)}))
    return models


def closest(dist2, ids):
    values = dist2[ids]
    minimum = values.min()
    tied = ids[values <= minimum + DISTANCE_TIE_SQUARED]
    selected = int(tied.min())
    return selected, float(np.sqrt(dist2[selected])), len(tied)


def prepare(args):
    started = monotonic()
    torch.set_num_threads(1)
    target = offgrid_path(args.output, "runtime")
    if target.exists():
        raise FileExistsError(target)
    given, ids64, clean, allowed, identity = load_tune()
    if args.limit is not None and not 1 <= args.limit <= len(given["tokens"]):
        raise ValueError("Smoke limit should use a nonempty prefix of the 512-scene TUNE panel")
    take = slice(None, args.limit)
    tokens, logs, sessions = (given[key][take] for key in ("tokens", "logs", "sessions"))
    ids64 = ids64[take]
    model = model_spec(args.model, tokens, allowed)
    vocab_file = TASK / "results/drivesuprim-pack/vocab_10hz.npy"
    identity["public_10hz_bank_sha256"] = verified(vocab_file, DRIVESUPRIM_VOCAB_SHA256)
    raw = np.load(vocab_file, mmap_mode="r", allow_pickle=False)
    if raw.shape != (8192, 40, 3) or raw.dtype != np.float32:
        raise ValueError("Unexpected shared action bank shape")
    public = np.asarray(raw[:, 4::5], dtype=np.float64)
    rng = np.random.default_rng(PUBLIC_SEED)
    subset = np.sort(rng.choice(len(public), 2048, replace=False))
    clean_geometry, public_geometry = embed_actor(clean), embed_actor(public)
    model_geometry = [embed_actor(poses) for _, poses, _ in model]
    groups = (len(tokens), len(model), len(BANKS))
    lookup = np.zeros(groups, dtype=np.int64)
    action_ids = np.full(groups, -1, dtype=int)
    distances = np.zeros(groups, dtype=np.float64)
    ties = np.ones(groups, dtype=int)
    offsets = [0]
    poses, candidate_keys = [], []
    clean_full, public_full = np.arange(256), np.arange(8192)

    for i, token in enumerate(tokens):
        unique = {}
        for m, (name, all_plans, _) in enumerate(model):
            feature = model_geometry[m][i]
            cd, pd = clean_geometry - feature, public_geometry - feature
            clean_d2, public_d2 = (np.einsum("ij,ij->i", value, value) for value in (cd, pd))
            projections = [closest(dist, choices) for dist, choices in ((clean_d2, ids64[i]), (clean_d2, clean_full),
                            (public_d2, subset), (public_d2, public_full))]
            menu = [(f"actual:{name}", all_plans[i])]
            for j, (action, distance, n_ties) in enumerate(projections, start=1):
                pool, prefix = (clean, "clean") if j < 3 else (public, "public")
                menu.append((f"{prefix}:{action:04d}", pool[action]))
                action_ids[i, m, j], distances[i, m, j], ties[i, m, j] = action, distance, n_ties
            for j, (key, pose) in enumerate(menu):
                previous = unique.get(key)
                if previous is None:
                    previous = len(poses)
                    unique[key] = previous
                    poses.append(pose)
                    candidate_keys.append(key)
                elif not np.array_equal(poses[previous], pose):
                    raise ValueError(f"A shared candidate ID changed geometry for TUNE {token}")
                lookup[i, m, j] = previous
        offsets.append(len(poses))
    if np.any(distances[..., 2] > distances[..., 1] + np.sqrt(DISTANCE_TIE_SQUARED)) or np.any(
            distances[..., 4] > distances[..., 3] + np.sqrt(DISTANCE_TIE_SQUARED)):
        raise ValueError("A larger nested vocabulary produced a geometrically more distant projection")
    pending = target.with_name(f"offgrid-stage-{uuid4().hex}")
    pending.mkdir(parents=True)
    path = pending / "menu.npz"
    save(path, {"tokens": tokens, "sessions": sessions, "logs": logs, "row": np.arange(len(tokens)), "offsets": np.asarray(offsets),
                "poses": np.asarray(poses, dtype=np.float64), "candidate_ids": np.asarray(candidate_keys), "slot_map": lookup,
                "action_ids": action_ids, "phi_distances": distances, "distance_ties": ties, "clean64_ids": ids64, "public2048_ids": subset})
    write(pending / "complete.json", {"status": "prepared_tune", "split": "TUNE", "scenes": len(tokens), "max_tune_panel": 512,
          "sessions": len(set(sessions)), "models": [item[0] for item in model], "model_files": {name: ref for name, _, ref in model},
          "banks": BANKS, "input_sha256": digest(path), "sources": identity, "public_subset_seed": PUBLIC_SEED,
          "distance_tie_squared_tolerance": DISTANCE_TIE_SQUARED, "number_slots": int(lookup.size),
          "unique_per_scene_total": len(poses), "deduplicated_slots": int(lookup.size) - len(poses),
          "actor_source_sha256": digest(TASK / "src/direct_actor.py"), "scorer_source_sha256": digest(TASK / "src/score_candidates.py"),
          "elapsed_s": monotonic() - started})
    pending.rename(target)
    print(f"TUNE scenes={len(tokens)} models={len(model)} raw slots={lookup.size} distinct candidates={len(poses)}")


def frozen_menu(folder):
    path = offgrid_path(folder, "runtime").resolve(strict=True)
    info = read(path / "complete.json")
    verified(path / "menu.npz", info["input_sha256"])
    if (info["status"], info["split"], tuple(info["banks"]), info["scorer_source_sha256"]) != (
            "prepared_tune", "TUNE", BANKS, digest(TASK / "src/score_candidates.py")):
        raise ValueError("Unexpected or changed TUNE preparation")
    with np.load(path / "menu.npz", allow_pickle=False) as archive:
        menu = {key: archive[key] for key in archive.files}
    return path, info, menu


def score(args):
    started = monotonic()
    root, info, menu = frozen_menu(args.input)
    destination = offgrid_path(args.output, "runtime")
    if destination.exists():
        raise FileExistsError(destination)
    if not 1 <= args.workers <= len(os.sched_getaffinity(0)):
        raise ValueError("Requested official scoring workers exceed CPU allocation")
    binding_data = native.BINDING.read_bytes()
    cohort_cases = native.load_cohort(binding_data, "TUNE")
    if (len(menu["tokens"]) != info["scenes"] or len(set(menu["tokens"])) != info["scenes"]
            or set(menu["tokens"]) - cohort_cases.keys()):
        raise ValueError("Scoring target exceeds registered TUNE scenes")
    destination.mkdir(parents=True)
    engine = score_candidates.CandidateScorer(native.VERSION[args.protocol], destination)
    score_candidates.engine = engine
    offsets = menu["offsets"]
    total = len(menu["poses"])
    values = np.empty((total, len(engine.names)), dtype=np.float64)
    times = []

    def choices():
        for i, token in enumerate(menu["tokens"]):
            span = slice(offsets[i], offsets[i+1])
            ids = menu["candidate_ids"][span]
            if not len(ids) or len(set(ids)) != len(ids):
                raise ValueError("Ragged scorer received a repeated or empty candidate ID")
            yield str(token), cohort_cases[str(token)], menu["poses"][span], 64, len(ids)

    def collect(results):
        for row, (scores, detail) in enumerate(results):
            values[offsets[row]:offsets[row+1]] = scores
            times.append(detail)

    if args.workers == 1:
        collect(map(score_candidates.run_scene, choices()))
    else:
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
            collect(pool.map(score_candidates.run_scene, choices(), chunksize=1))
    if sum(unit["verified"] for unit in times) != total:
        raise ValueError("Expected singleton verification of every distinct candidate")
    values_path = destination / "native.npz"
    save(values_path, {"tokens": menu["tokens"], "offsets": offsets, "candidate_ids": menu["candidate_ids"], "values": values})
    with (destination / "per-scene.jsonl").open("x") as file:
        for row in times:
            file.write(json.dumps(row, allow_nan=False) + "\n")
    write(destination / "complete.json", {"status": "complete_tune", "protocol": args.protocol, "split": "TUNE", "scenes": len(times),
          "metric_names": engine.names, "scored_candidates": total, "official_singletons_verified": total,
          "max_error_by_metric": {name: max(row["max_error_by_metric"][name] for row in times) for name in engine.names},
          "menu_sha256": info["input_sha256"], "prepared_receipt_sha256": digest(root / "complete.json"),
          "binding_sha256": digest(native.BINDING), "scorer_source_sha256": digest(TASK / "src/score_candidates.py"),
          "files_sha256": {path.name: digest(path) for path in (values_path, destination / "per-scene.jsonl")},
          "elapsed_s": monotonic()-started, "worker_seconds": {key: sum(row[key] for row in times) for key in ("cache_s", "batch_s", "singleton_s")}})
    print(f"Official {args.protocol} TUNE: {total} unique candidates across {len(times)} scenes verified")


if __name__ == "__main__":
    root = argparse.ArgumentParser(description=__doc__)
    actions = root.add_subparsers(dest="mode", required=True)
    prep = actions.add_parser("prepare")
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--model", action="append", help="Repeat NAME=TUNE-plans.json to replace the three default models")
    prep.add_argument("--limit", type=int, help="Smoke subset of the frozen TUNE panel")
    run = actions.add_parser("score")
    run.add_argument("--input", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--protocol", choices=("v1", "v2"), required=True)
    run.add_argument("--workers", type=int, default=1)
    view = actions.add_parser("summarize")
    view.add_argument("--input", type=Path, required=True)
    view.add_argument("--v1", required=True, type=Path)
    view.add_argument("--v2", required=True, type=Path)
    view.add_argument("--output", required=True, type=Path)
    args = root.parse_args()
    if args.mode == "prepare":
        prepare(args)
    elif args.mode == "score":
        score(args)
    else:
        from offgrid_summary import summarize

        summarize(args)
