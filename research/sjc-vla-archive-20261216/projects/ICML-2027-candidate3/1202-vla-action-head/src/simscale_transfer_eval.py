"""Evaluate the fixed co-training grid on held-out TRAIN-parent SimScale observations."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import fcntl
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

import numpy as np

import clean_bank as bank
from clean_bank_api import CleanActionBank
from clean_bank_score import V2_FIELDS
from simscale_panel import PANEL, ROOT


FEATS = ROOT / "cache/simscale-prefix-v1"
NATIVE = ROOT / "cache/simscale-native-v1"
GEOMETRY = ROOT / "cache/clean-execution/geometry.npz"
TRAINED = ROOT / "runs/simscale-cotrain-20k-v1"
FIXTURE = ROOT / "runs/simscale-cotrain-fixture/synthetic_both-s1202"
EVIDENCE = ROOT / "evidence/simscale-transfer"
RECIPES = ("extra_real", "synthetic_imitation", "synthetic_native", "synthetic_both")
SEEDS = (1202, 1203, 1204, 1205)
RUNS = tuple((recipe, seed) for recipe in RECIPES for seed in SEEDS)
MEASURES = (*V2_FIELDS, "raw_gate", "D_m", "gate_times_D_m")
BLOCK = 24
INTERVAL = .5
EPOCH = 24
SOURCE_HALF = "native v2.2 synthetic frozen teacher traffic replay, 4 seconds, no EC or human override"


def local(path):
    path = path.resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Write transfer artifacts only under the task package")
    return path


def ref(path):
    return {"path": str(path), "sha256": bank.score.retry(lambda: bank.score.digest(path))}


def stable(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.is_file():
        if bank.score.read(path) != value:
            raise ValueError(f"Changed frozen artifact {path}")
    else:
        bank.score.dump(path, value)


def artifact(path, **arrays):
    temp = path.with_name(f".{path.name}.{uuid4().hex}.npz")
    try:
        np.savez_compressed(temp, **arrays)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def roster():
    panel = bank.score.read(PANEL)
    files = {"uid": "tokens", "origin": "parents", "session": "sessions", "part": "parts", "teacher": "teachers"}
    observed = bank.score.read(FEATS / "PASS.json")
    rows = panel["rows"]
    if (observed["status"], observed["observations"], observed["panel_sha256"], observed["uid_sha256"]) != (
            "PASS", len(rows), ref(PANEL)["sha256"], ref(FEATS / "tokens.npy")["sha256"]):
        raise ValueError("Expected the frozen synthetic feature export")
    for key, name in files.items():
        if not np.array_equal(np.load(FEATS / f"{name}.npy", allow_pickle=False), [r[key] for r in rows]):
            raise ValueError(f"Frozen synthetic observation identities changed in {name}")
    source = bank.score.read(bank.DATA)
    train = {source["rows"][i]["token"]: source["rows"][i]["session"] for i in source["indices"]["TRAIN"]}
    grouped = defaultdict(set)
    for row in rows:
        if train.get(row["origin"]) != row["session"]:
            raise ValueError("Found a synthetic parent outside frozen original TRAIN")
        grouped[row["part"]].add(row["session"])
    if any(grouped[a] & grouped[b] for a, b in (("fit", "val"), ("fit", "hold"), ("val", "hold"))):
        raise ValueError("Synthetic fit, val, and holdout original recordings overlap")
    selected = [(i, row) for i, row in enumerate(rows) if row["teacher"] == "pdm" and row["part"] in ("val", "hold")]
    if len(selected) != 3072 or len({r["uid"] for _, r in selected}) != len(selected):
        raise ValueError("Wrong frozen PDM-only assessment cohort")
    for part, recordings in (("val", 12), ("hold", 22)):
        counts = Counter(row["origin"] for _, row in selected if row["part"] == part)
        if len(counts) != 512 or set(counts.values()) != {3} or len(grouped[part]) != recordings:
            raise ValueError("Wrong parent-balanced assessment panel")
    return selected


def policy_name(recipe, seed):
    return f"{recipe}-s{seed}"


def register(path):
    rows = roster()
    stable(path, {"status": "PASS", "source": ref(PANEL), "feature_receipt": ref(FEATS / "PASS.json"),
                  "training_parent_manifest": ref(bank.DATA), "scene_count": len(rows),
                  "source_scope": "PDM val and hold siblings only, all parents on original TRAIN",
                  "policies": [{"recipe": r, "seed": s, "name": policy_name(r, s), "epoch": EPOCH,
                                "checkpoint": str(TRAINED / policy_name(r, s) / "fixed.pt")} for r, s in RUNS],
                  "primary_candidates": 1024, "observed_menu_candidates": 64, "score_contract": SOURCE_HALF})


def freeze(out, registration):
    register(registration)
    main = bank.score.read(TRAINED / "PASS.json")
    if main["status"] != "PASS" or main["runs"] != 16:
        raise ValueError("All sixteen pre-registered fixed checkpoints are required")
    setup = bank.score.read(registration)
    for row in setup["policies"]:
        root = Path(row["checkpoint"]).parent
        source = bank.score.read(root / "PASS.json")
        identity = source["identity"]
        if (source["status"], identity["recipe"], identity["seed"], identity["epochs"], identity["smoke"],
                identity["real_panel"], identity["synthetic_available"]) != (
                "PASS", row["recipe"], row["seed"], EPOCH, False, "TRAIN-20k", 9216):
            raise ValueError(f"Unmatched fixed training identity at {root}")
        row["checkpoint_sha256"] = ref(Path(row["checkpoint"]))["sha256"]
    record = {"registration": ref(registration), "training_completion": ref(TRAINED / "PASS.json"),
              "policy_geometry": ref(GEOMETRY), "codebook": ref(bank.ROOT / "BANK.npz"), **setup}
    stable(out / "seal.json", record)
    return record


def predict_actions(checkpoint, sample, device, batch, expected=None):
    import torch
    from clean_head import CleanConfig, CleanHead

    torch.set_num_threads(1)
    cfg = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if expected is not None and (not Path(checkpoint).is_file() or ref(checkpoint)["sha256"] != expected["checkpoint_sha256"] or
            (cfg["seed"], cfg["epoch"], cfg["identity"]["recipe"]) != (expected["seed"], EPOCH, expected["recipe"])):
        raise ValueError(f"Changed fixed checkpoint {checkpoint}")
    model = CleanHead(CleanConfig(**cfg["config"]), GEOMETRY, device)
    model.load_state_dict(cfg["model"], strict=True)
    model.eval()
    prefix, aux = [np.load(FEATS / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in ("prefix", "aux")]
    candidate = CleanActionBank()
    np.testing.assert_array_equal(model.poses.cpu().numpy(), candidate.poses)
    ids_full, ids_menu = [], []
    with torch.no_grad():
        for start in range(0, len(sample), batch):
            chunk = sample[start:start+batch]
            indices = [i for i, _ in chunk]
            tokens = [row["uid"] for _, row in chunk]
            p = torch.as_tensor(prefix[indices], device=device)
            aux_values = aux[indices]
            raw_aux = torch.as_tensor(aux_values, device=device)
            menu = torch.as_tensor(candidate.candidate_ids(aux_values, tokens).astype(np.int64), device=device)
            context = torch.autocast("cuda", dtype=torch.bfloat16) if str(device).startswith("cuda") else nullcontext()
            with context:
                main, j, active = model.decide(p, raw_aux, None, model.cfg.budget)
                other, _, _ = model.decide(p, raw_aux, menu, model.cfg.budget)
            if (active is None or active.shape != (len(chunk), 1024) or not torch.equal(main, j)
                    or not torch.equal(torch.sort(active, dim=1).values, torch.arange(1024, device=device).expand_as(active))):
                raise ValueError("Deployment did not evaluate the complete physical action vocabulary")
            ids_full.extend(main.cpu().tolist())
            ids_menu.extend(other.cpu().tolist())
    return np.asarray(ids_full, dtype=np.int64), np.asarray(ids_menu, dtype=np.int64)


def predict_rank(out, rank, batch):
    import torch

    if torch.cuda.device_count() != 1:
        raise ValueError("Each fixed SimScale policy should own one original device rank")
    schedule = bank.score.read(out / "seal.json")
    entry = schedule["policies"][rank]
    sample = roster()
    path = out / f"{entry['name']}.npz"
    common = {"seal_sha256": ref(out / "seal.json")["sha256"], "checkpoint_sha256": entry["checkpoint_sha256"]}
    receipt = path.with_suffix(".json")
    if receipt.is_file():
        if bank.score.read(receipt) != common | {"prediction": ref(path), "rows": len(sample)}:
            raise ValueError(f"Changed predictions at {path}")
        return
    full, menu = predict_actions(Path(entry["checkpoint"]), sample, "cuda:0", batch, entry)
    artifact(path, uid=[r["uid"] for _, r in sample], ix=[i for i, _ in sample], action_id=full, menu_action_id=menu)
    stable(receipt, common | {"prediction": ref(path), "rows": len(sample)})


def predict(out, registration, batch):
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(devices) != len(RUNS) or len(set(devices)) != len(RUNS):
        raise ValueError("Explicit sixteen-device allocation required")
    schedule = freeze(out, registration)
    jobs = []
    try:
        for rank, device in enumerate(devices):
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": device}
            path = out / f"rank-{rank:02d}.log"
            with path.open("a") as log:
                cli = [sys.executable, "-B", str(Path(__file__).resolve()), "rank", "--output", str(out),
                       "--rank", str(rank), "--batch", str(batch)]
                jobs.append(subprocess.Popen(cli, env=env, stdout=log, stderr=subprocess.STDOUT))
        codes = [p.wait() for p in jobs]
    finally:
        for job in jobs:
            if job.poll() is None:
                job.terminate()
        for job in jobs:
            job.wait()
    if any(codes):
        raise RuntimeError(f"SimScale fixed-policy producer exits: {codes}")
    files = [bank.score.read(out / f"{row['name']}.json") for row in schedule["policies"]]
    if any(row["rows"] != 3072 or row["seal_sha256"] != ref(out / "seal.json")["sha256"] for row in files):
        raise ValueError("Incomplete fixed policy prediction stage")
    stable(out / "PREDICT.json", {"status": "PASS", "policies": len(files), "rows": 3072, "files": files})


def boot_native(runtime):
    global actions
    bank.score.initialize("v2.2", "TRAIN", INTERVAL, runtime)
    actions = CleanActionBank().poses


def native_cache(row):
    from navsim.common.enums import SceneFrameType

    uid = row["uid"]
    path = NATIVE / "metric_caches" / uid[:2] / f"{uid}.pkl.xz"
    record = bank.score.load_cache(path)
    if (record.scene_type != SceneFrameType.SYNTHETIC or record.human_trajectory is not None or
            record.log_name != Path(row["file"]).stem or Path(record.file_path) != path or
            record.timepoint.time_us != record.ego_state.time_point.time_us):
        raise ValueError(f"Wrong synthetic replay cache identity for {uid}")
    return record


def native_measure(cache, uid, index):
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex as W

    result = bank.score.score_plan(cache, actions[index], "v2.2", "TRAIN", cache.log_name, uid)
    gate = float(result["multiplicative_metrics_prod"])
    d = float(bank.score.scorer._progress_raw[1])
    weights = result["weighted_metrics_array"].copy()
    weights[W.TWO_FRAME_EXTENDED_COMFORT] = 0
    score = gate * (weights * result["weighted_metrics"]).sum() / weights.sum()
    if (result["ego_simulated_states"].shape != (41, 11) or weights.sum() != 14 or d < 0 or
            gate != bank.score.scorer._multi_metrics[:, 1].prod() or not np.isfinite([d, gate, score]).all() or not 0 <= score <= 1):
        raise ValueError(f"Invalid 4-second official synthetic replay for {uid}")
    return np.asarray([*(result[k] for k in V2_FIELDS[:-1]), score, gate, d, gate*d], dtype=np.float64)


def measure_block(block):
    values, distinct = [], []
    for row, chosen in block:
        cache = native_cache(row)
        results = {index: native_measure(cache, row["uid"], index) for index in np.unique(chosen)}
        values.append(np.stack([results[index] for index in chosen]))
        distinct.append(len(results))
    return np.stack(values), np.asarray(distinct, dtype=np.int16)


def actual_predictions(out, sample):
    record = bank.score.read(out / "PREDICT.json")
    if record["status"] != "PASS" or record["policies"] != 16 or record["rows"] != len(sample):
        raise ValueError("Missing predictions from pre-registered fixed arms")
    frozen = bank.score.read(out / "seal.json")
    seal_sha = ref(out / "seal.json")["sha256"]
    if frozen["codebook"] != ref(bank.ROOT / "BANK.npz") or frozen["policy_geometry"] != ref(GEOMETRY):
        raise ValueError("The executed action vocabulary or geometry changed after prediction")
    uids = [row["uid"] for _, row in sample]
    fields = [[], []]
    for member, declared in zip(record["files"], frozen["policies"], strict=True):
        binding = member["prediction"]
        path = Path(binding["path"])
        if (path != out / f"{declared['name']}.npz" or ref(path) != binding or
                member["checkpoint_sha256"] != declared["checkpoint_sha256"] or member["seal_sha256"] != seal_sha):
            raise ValueError(f"Changed prediction artifact {path}")
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data["uid"], uids) or not np.array_equal(data["ix"], [i for i, _ in sample]):
                raise ValueError("Predictions changed assessment member order")
            for accum, key in zip(fields, ("action_id", "menu_action_id"), strict=True):
                values = data[key]
                if values.shape != (len(sample),) or values.dtype.kind not in "iu" or (values < 0).any() or (values >= 1024).any():
                    raise ValueError(f"Invalid candidate ID in {path}")
                accum.append(values)
    return [np.stack(x, axis=1) for x in fields]


def score_primary(out, workers):
    started = monotonic()
    sample = roster()
    full, _ = actual_predictions(out, sample)
    ready = bank.score.read(NATIVE / "PASS.json")
    source = bank.score.read(NATIVE / "seal.json")
    if (ready["status"], ready["rows"], source["panel_sha256"]) != ("PASS", 16384, ref(PANEL)["sha256"]) or ready["max_abs_error"] > 1e-9:
        raise ValueError("The native synthetic replay assembly has not passed")
    identity = {"prediction": ref(out / "PREDICT.json"), "native_seal": ref(NATIVE / "seal.json"),
                "native_completion": ref(NATIVE / "PASS.json"), "method": ref(Path(__file__)),
                "scene_count": len(sample), "policies": full.shape[1], "field_names": list(MEASURES), "block": BLOCK}
    stage = out / "native-blocks"
    stage.mkdir(exist_ok=True)
    stable(stage / "seal.json", identity)
    seal = ref(stage / "seal.json")["sha256"]
    pending = []
    paths = []
    with (stage / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for i in range(0, len(sample), BLOCK):
            path = stage / f"block-{i:04d}.npz"
            receipt = path.with_suffix(".json")
            uids = [r["uid"] for _, r in sample[i:i+BLOCK]]
            if receipt.is_file():
                if bank.score.read(receipt) != {"seal": seal, "artifact": ref(path), "uid": uids}:
                    raise ValueError(f"Changed native block {path}")
            else:
                pending.append((path, receipt, uids, [(r, ids) for (_, r), ids in zip(sample[i:i+BLOCK], full[i:i+BLOCK], strict=True)]))
            paths.append(path)
        if pending:
            with ProcessPoolExecutor(max_workers=min(workers, len(pending)), mp_context=mp.get_context("spawn"),
                                     initializer=boot_native, initargs=(out / "runtime",)) as pool:
                for i, (entry, (values, distinct)) in enumerate(zip(pending, pool.map(measure_block, (b[3] for b in pending)), strict=True), 1):
                    path, receipt, uids, _ = entry
                    artifact(path, uid=uids, values=values, distinct=distinct)
                    stable(receipt, {"seal": seal, "artifact": ref(path), "uid": uids})
                    if i % 12 == 0 or i == len(pending):
                        print(f"Native SimScale selected actions: {i}/{len(pending)} missing chunks filled", flush=True)
        values, calls = [], []
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                values.append(data["values"])
                calls.append(data["distinct"])
        result = out / "native-actions.npz"
        artifact(result, uid=[r["uid"] for _, r in sample], action_id=full, values=np.concatenate(values),
                 names=MEASURES, distinct=np.concatenate(calls))
        receipt = out / "NATIVE.json"
        summary = {"status": "PASS", "scored": ref(result), "panel_rows": len(sample), "policies": len(RUNS),
                   "unique_singleton_calls": int(np.concatenate(calls).sum()), "contract": SOURCE_HALF, "rows_per_block": BLOCK}
        stable(receipt, summary)
        print(f"Native SimScale selected-action scoring took {monotonic()-started:.1f} s", flush=True)


def paired(data, sessions, seed, draws):
    # data: [seed, parent, metric]; resample whole source recordings of equal-weight parents.
    groups, group_ix = np.unique(sessions, return_inverse=True)
    count = np.bincount(group_ix)
    record = np.random.default_rng(seed).integers(len(groups), size=(draws, len(groups)))
    mean_by_parent = data.mean(axis=0)
    sums = np.zeros((len(groups), data.shape[-1]), dtype=np.float64)
    np.add.at(sums, group_ix, mean_by_parent)
    boot = sums[record].sum(axis=1) / count[record].sum(axis=1)[:, None]
    return {"point": data.mean(axis=(0, 1)).tolist(), "per_seed": data.mean(axis=1).tolist(),
            "ci95": np.quantile(boot, (.025, .975), axis=0).T.tolist()}


def analyze(out, draws, seed):
    rows = roster()
    actual, menu_action = actual_predictions(out, rows)
    proof = bank.score.read(out / "NATIVE.json")
    packed = out / "native-actions.npz"
    if proof["status"] != "PASS" or proof["scored"] != ref(packed):
        raise ValueError("Native selected-action results not accepted")
    with np.load(packed, allow_pickle=False) as selected:
        measures = selected["values"]
        if (not np.array_equal(selected["action_id"], actual) or tuple(selected["names"]) != MEASURES or
                not np.array_equal(selected["uid"], [row["uid"] for _, row in rows]) or
                measures.shape != (len(rows), len(RUNS), len(MEASURES)) or not np.isfinite(measures).all()):
            raise ValueError("Native outputs changed candidate IDs or metric order")
    label_file = NATIVE / "labels.npz"
    source = bank.score.read(NATIVE / "PASS.json")
    if source["sha256"] != ref(label_file)["sha256"]:
        raise ValueError("The separate observed-menu diagnostics changed")
    ordered = np.asarray([i for i, _ in rows])
    with np.load(label_file, allow_pickle=False) as raw:
        if not np.array_equal(raw["uid"][ordered], [r["uid"] for _, r in rows]):
            raise ValueError("Menu truth differs from observation membership")
        menu_ids = raw["ids"][ordered].astype(np.int64)
        menu = raw["values"][ordered]
    full_on_menu = actual[:, :, None] == menu_ids[:, None, :]
    menu_on_menu = menu_action[:, :, None] == menu_ids[:, None, :]
    if not (menu_on_menu.sum(axis=-1) == 1).all():
        raise ValueError("The observed-only menu generator changed published menu identity")
    match = full_on_menu.any(axis=-1)
    joined = menu[np.arange(len(rows))[:, None], full_on_menu.argmax(axis=-1)]
    max_error = float(np.abs(measures[..., :len(V2_FIELDS)][match] - joined[match]).max(initial=0))
    if max_error > 1e-9:
        raise ValueError("Native selected-action scores fail overlap agreement with sealed menu labels")
    menu_values = menu[np.arange(len(rows))[:, None], menu_on_menu.argmax(axis=-1), -1]
    oracle = menu[..., -1].max(axis=-1)
    by_part = {}
    for part in ("val", "hold"):
        groups = defaultdict(list)
        for i, (_, row) in enumerate(rows):
            if row["part"] == part:
                groups[row["origin"]].append(i)
        parents = np.array(list(groups.values()), dtype=np.int64)
        sessions = np.array([rows[i][1]["session"] for i in parents[:, 0]])
        vs = measures[parents].mean(axis=1).transpose(1, 0, 2).reshape(len(RECIPES), len(SEEDS), len(parents), len(MEASURES))
        per_run = {policy_name(r, s): dict(zip(MEASURES, vs[i, j].mean(axis=0).tolist(), strict=True))
                   for i, r in enumerate(RECIPES) for j, s in enumerate(SEEDS)}
        diffs = {name: paired(vs[i] - vs[0], sessions, seed, draws) for i, name in enumerate(RECIPES[1:], 1)}
        menu_arm = menu_values[parents].mean(axis=(0, 1))
        head_coverage = match[parents].mean(axis=(0, 1))
        diagnostics = {policy_name(r, s): {"64_menu_policy_noEC": float(menu_arm[j]),
                         "all_1024_selected_in_menu_fraction": float(head_coverage[j])} for j, (r, s) in enumerate(RUNS)}
        by_part[part] = {"parents": len(parents), "source_recordings": len(set(sessions)), "observations": parents.size,
                         "all_1024_native_by_policy": per_run, "all_1024_paired_differences_vs_equal_seed_extra_real": diffs,
                         "menu_diagnostic_only": {"observed_64_candidate_oracle": float(oracle[parents].mean()), "policies": diagnostics}}
    report = {"status": "PASS", "role": "all 16 policies fixed before validation or holdout readout; no held-out model choice",
              "scope": "PDM synthetic children of original TRAIN parents; disjoint source recordings",
              "protocol": SOURCE_HALF, "fields_in_order": list(MEASURES), "score_and_gate_units": "fraction", "distance_units": "meters",
              "seeds": list(SEEDS), "baseline": "extra_real", "pc_bootstrap_draws": draws, "pc_bootstrap_seed": seed,
              "bootstrap_unit": "source recording; means are equal over parents, three PDM siblings, and four fixed seeds",
              "native_vs_menu_overlap_max_abs_error": max_error, "native": ref(out / "NATIVE.json"),
              "parts": by_part}
    stable(out / "REPORT.json", report)


def fixture(out):
    import torch
    import clean_train
    import clean_bank_score

    rows = roster()
    sample = [next((i, row) for i, row in rows if row["part"] == part and
              (NATIVE / "metric_caches" / row["uid"][:2] / f"{row['uid']}.pkl.xz").exists()) for part in ("val", "hold")]
    full, menu = predict_actions(FIXTURE / "fixed.pt", sample, "cpu", 2)
    chk = torch.load(FIXTURE / "fixed.pt", map_location="cpu", weights_only=False)
    from clean_head import CleanConfig, CleanHead

    model = CleanHead(CleanConfig(**chk["config"]), GEOMETRY, "cpu")
    model.load_state_dict(chk["model"], strict=True)
    indices = [i for i, _ in sample]

    class Observed:
        tokens = [r["uid"] for _, r in sample]
        prefix, aux = [torch.as_tensor(np.load(FEATS / f"{k}.npy", mmap_mode="r", allow_pickle=False)[indices]) for k in ("prefix", "aux")]

        def __len__(self):
            return len(indices)

    with TemporaryDirectory(prefix=".simscale-transfer-check-", dir=out) as tmp:
        target = Path(tmp) / "actions.npz"
        clean_train.evaluate(model, Observed(), model.cfg.budget, "all", batch=2, out=target)
        with np.load(target, allow_pickle=False) as native_choice:
            np.testing.assert_array_equal(native_choice["action_id"], full)
            np.testing.assert_array_equal(native_choice["poses"], CleanActionBank().poses[full])
    boot_native(out / "runtime")
    clean_bank_score.poses = actions
    check_count, error = 0, 0.0
    for (_, row), pair in zip(sample, np.stack((full, menu), axis=-1), strict=True):
        cache = native_cache(row)
        for index in np.unique(pair):
            recorded = native_measure(cache, row["uid"], index)
            official = clean_bank_score.native_labels(cache, index, "v2.2", "TRAIN", cache.log_name, row["uid"])
            error = max(error, float(np.max(np.abs(recorded[:len(V2_FIELDS)] - official))))
            np.testing.assert_allclose(recorded[:len(V2_FIELDS)], official, atol=1e-9, rtol=0)
            check_count += 1
    stable(out / "PASS.json", {"status": "PASS", "real_pdm_val_and_hold_caches_checked": len(sample), "independent_calls": check_count,
                              "max_native_score_error": error, "full_1024_decision_matches_original_evaluate": True,
                              "fixture_checkpoint": ref(FIXTURE / "fixed.pt"), "read_training_labels": False})
    print("PASS actual checkpoint inference + matching synthetic singleton scoring", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "fixture", "predict", "rank", "score", "analyze"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--registration", type=Path, default=EVIDENCE / "registration.json")
    parser.add_argument("--rank", type=int, choices=range(16))
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()
    args.output, args.registration = map(local, (args.output, args.registration))
    if args.phase == "register":
        register(args.output)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        if args.phase == "fixture":
            fixture(args.output)
        elif args.phase == "predict":
            predict(args.output, args.registration, args.batch)
        elif args.phase == "rank":
            predict_rank(args.output, args.rank, args.batch)
        elif args.phase == "score":
            score_primary(args.output, args.workers)
        else:
            analyze(args.output, args.draws, args.seed)
