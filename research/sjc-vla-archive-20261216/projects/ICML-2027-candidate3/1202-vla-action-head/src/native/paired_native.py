"""Pack released IL commands or compare frozen native result rows with the released IL."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import score
from stage_baselines import IL, REC_CAMERA


BASELINES = score.TASK / "evidence/native/baselines"
PANELS = score.TASK / "evidence/native/tune-panels"
SCOPES = {"tune-dev": "TUNE", "tune-confirmation": "TUNE", "navtest": "TEST", "navhard": "NAVHARD"}
OLD_IL = score.WORKSPACE / "ReCogDrive/1010-il_baseline"


def ref(path):
    return {"path": str(path), "sha256": score.retry(lambda: score.digest(path))}


def verify(source):
    path = Path(source["path"])
    if ref(path)["sha256"] != source["sha256"]:
        raise ValueError(f"Archived source changed at {path}")
    return path


def cohort(scope, version):
    split = SCOPES[scope]
    if split == "NAVHARD" and version != "v2.2":
        raise ValueError("NAVHARD requires the official v2.2 two-stage benchmark")
    cases, mapping, source = score.population(split, version)
    panel = None
    if split == "TUNE":
        panel = PANELS / f"{scope.removeprefix('tune-')}.json"
        manifest = score.read(panel)
        if manifest["source_sha256"] != ref(source)["sha256"]:
            raise ValueError("Changed TUNE population source")
        tokens = manifest["tokens"]
        accepted_counts = {"tune-dev": 1577, "tune-confirmation": 15859}
        selected_logs = {cases[t][0] for t in tokens}
        if len(tokens) != accepted_counts[scope] or set(tokens) != {t for t, (log, _) in cases.items() if log in selected_logs}:
            raise ValueError("TUNE must preserve the frozen complete logs for native EC")
    else:
        tokens = list(cases)
    if len(tokens) != len(set(tokens)) or any(token not in cases for token in tokens):
        raise ValueError("Unexpected duplicate or out-of-split tokens")
    sessions = None
    if split != "NAVHARD":
        metadata = score.read(source)
        sessions = {metadata["rows"][i]["token"]: metadata["rows"][i]["session"] for i in metadata["indices"][split]}
    return split, tokens, cases, mapping, sessions, {"population": ref(source), "panel": ref(panel) if panel else None}


def archive_rows(scope, version, family):
    split = SCOPES[scope]
    if family == "fresh-camera":
        if split != "TEST":
            raise ValueError("The verified fresh-camera IL archive only covers NAVTEST")
        archive = score.read(BASELINES / "historical-test-outcomes.json")["counted_results"]
        spec = archive[f"NAVTEST-{version}"]["ReCogDrive2B-IL"]
        verify(spec["acceptance"])
        return [dict(spec["source"], name="IL-camera-root20261202-S0", expected=spec["metrics"], expected_rows=12146)]
    if version == "v1.1":
        acceptance = score.read(OLD_IL / "evidence/full_baseline_acceptance.json")
        summary_path = OLD_IL / "results/summary.json"
        if not acceptance["passed"] or acceptance["summary_sha256"] != ref(summary_path)["sha256"]:
            raise ValueError("Changed archived original IL v1.1 acceptance")
        summary = score.read(summary_path)
        acceptance_ref = ref(OLD_IL / "evidence/full_baseline_acceptance.json")
        subset = "navtest" if split == "TEST" else "navtrain"
        rows = [r for r in summary["groups"] if r["cohort"] == subset]
        if sorted(r["seed_index"] for r in rows) != (list(range(5)) if subset == "navtest" else [0]):
            raise ValueError("Unexpected archived v1.1 IL noise schedule")
        return [{"name": f"IL-original-root20261008-S{r['seed_index']}", "path": str(OLD_IL / "results/scores.csv"),
                 "sha256": acceptance["scores_sha256"], "historical_v1_cohort": subset, "seed_index": r["seed_index"],
                 "expected": {"score": r["pdms"] / 100}, "expected_rows": r["cases"], "acceptance": acceptance_ref}
                for r in sorted(rows, key=lambda r: r["seed_index"])]
    path = IL / "summary" / split / "COMPLETE.json"
    archive = score.read(path)
    if not archive["original_unmodified_IL"] or archive["scenes"] != score.COUNTS[split]:
        raise ValueError("Unexpected frozen official IL snapshot")
    rows = sorted(archive["rows"], key=lambda row: row["noise"])
    if [row["noise"] for row in rows] != list(range(5)):
        raise ValueError("Expected all five independent frozen diffusion streams")
    return [dict(row["CSV"], name=f"IL-original-root20261008-S{row['noise']}", expected_rows=archive["scenes"],
                 expected={"score": row["ePDMS"] / 100} | ({"stage_one": row["stage_one"] / 100,
                                                          "stage_two": row["stage_two"] / 100} if split == "NAVHARD" else {}))
            for row in rows]


def native_rows(directory, names, split, version, tokens):
    path = directory / "summary.json"
    summary = score.read(path)
    if summary["split"] != split or summary["version"] != version or summary["tokens"] != len(tokens):
        raise ValueError("Frozen arm summary uses a different split, evaluator, or population size")
    seal = ref(directory / "seal.json")
    if summary["seal_sha256"] != seal["sha256"] or summary["units"] != "fraction":
        raise ValueError("Changed scoring seal or unexpected score units")
    if len(names) != len(set(names)):
        raise ValueError("Duplicate requested arm")
    return [{"name": name, "path": str(directory / f"{name}.csv"),
             "sha256": summary["policies"][name]["csv_sha256"], "expected_rows": len(tokens),
             "expected": summary["policies"][name], "result_summary": ref(path), "seal": seal} for name in names]


@lru_cache(maxsize=2)
def legacy_v1_table(path, digest):
    verify({"path": path, "sha256": digest})
    return pd.read_csv(path, usecols=["token", "cohort", "seed_index", *score.V1_FIELDS], dtype={"token": str},
                       float_precision="round_trip")


@lru_cache(maxsize=1)
def navtrain_tokens():
    return score.population("TRAIN", "v1.1")[0].keys() | score.population("TUNE", "v1.1")[0].keys()


def load_scores(spec, expected_tokens, allowed_full_tokens, fields, hard):
    path = Path(spec["path"])
    if "historical_v1_cohort" in spec:
        subset = spec["historical_v1_cohort"]
        raw = legacy_v1_table(path, spec["sha256"])
        frame = raw[(raw["cohort"] == subset) & (raw["seed_index"] == spec["seed_index"])]
        if subset == "navtrain":
            allowed_full_tokens = navtrain_tokens()
    else:
        verify(spec)
        frame = pd.read_csv(path, dtype={"token": str}, float_precision="round_trip")
    tokens = frame["token"].tolist()
    if (len(tokens) != len(set(tokens)) or len(tokens) != spec["expected_rows"] or
            set(tokens) not in (set(expected_tokens), set(allowed_full_tokens))):
        raise ValueError(f"Missing, duplicate or foreign native rows in {path}")
    if "valid" in frame and not frame["valid"].eq(True).all():
        raise ValueError(f"Invalid native row in {path}")
    frame = frame.set_index("token")
    numeric = frame[list(fields)].to_numpy(dtype=np.float64)
    ec = fields.index("two_frame_extended_comfort") if "two_frame_extended_comfort" in fields else None
    required = np.ones(len(fields), dtype=bool)
    if ec is not None and not hard:
        required[ec] = False
    available = np.isfinite(numeric)
    if (not available[:, required].all() or np.isinf(numeric).any() or
            np.any(numeric[available] < -1e-14) or np.any(numeric[available] > 1 + 1e-14)):
        raise ValueError(f"Invalid native metric values at {path}")
    if hard and ("weight" not in frame or not np.isfinite(frame["weight"]).all() or (frame["weight"] < 0).any()):
        raise ValueError(f"Missing or invalid official pseudo-closed-loop weights at {path}")
    return frame


def groups(frame, mapping, fields):
    """Produce each official group product and stage means using the run's own weights."""
    def branch(tokens):
        rows = frame.loc[tokens]
        weights = rows["weight"].to_numpy(dtype=np.float64)
        weight_sum = weights.sum()
        if weight_sum <= 0:
            raise ValueError(f"Zero official weight support for {tokens}")
        return (rows[list(fields)].to_numpy(dtype=np.float64) * weights[:, None]).sum(axis=0) / weight_sum

    score_out, stage1_out, stage2_out = [], [], []
    score_index = fields.index("score")
    for orig, prev in mapping:
        pairs = mapping[(orig, prev)]
        first, second = zip(*pairs, strict=True)
        s1 = np.stack([branch([orig]), branch([prev])])
        s2 = np.stack([branch(list(first)), branch(list(second))])
        score_out.append((s1 * s2).mean(axis=0))
        stage1_out.append(s1[:, score_index].mean())
        stage2_out.append(s2[:, score_index].mean())
    return np.column_stack((score_out, stage1_out, stage2_out))


def decode(spec, tokens, cases, mapping, fields):
    frame = load_scores(spec, tokens, cases, fields, mapping is not None)
    if mapping is None:
        values = frame.loc[tokens, list(fields)].to_numpy(dtype=np.float64)
        replay = {"score": float(frame["score"].mean())}
    else:
        values = groups(frame, mapping, fields)
        replay = dict(zip(("score", "stage_one", "stage_two"), values[:, [-3, -2, -1]].mean(axis=0), strict=True))
    for name, actual in replay.items():
        if name in spec["expected"] and not np.isclose(actual, spec["expected"][name], rtol=0, atol=1e-12):
            raise ValueError(f"Frozen summary differs from official {name} replay for {spec['name']}")
    return values


def contrasts(arm, control, unit_labels, fields, draws, seed):
    arm, control = np.asarray(arm), np.asarray(control)
    valid = np.isfinite(arm[0])
    if not all(np.array_equal(np.isfinite(stream), valid) for stream in (*arm, *control)):
        raise ValueError("Arms and fixed prediction streams disagree on metric eligibility")
    units, group_index = np.unique(unit_labels, return_inverse=True)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(len(units), size=(draws, len(units)))
    results = {}
    for j, field in enumerate(fields):
        present = valid[:, j]
        if not present.any():
            continue
        x, y = arm[:, present, j], control[:, present, j]
        delta = x.mean(axis=0) - y.mean(axis=0)
        count = np.bincount(group_index[present], minlength=len(units))
        sums = np.bincount(group_index[present], weights=delta, minlength=len(units))
        n_boot = count[sampled].sum(axis=1)
        available = n_boot > 0
        boot = sums[sampled].sum(axis=1)[available] / n_boot[available]
        results[field] = {"arm": float(x.mean()), "IL": float(y.mean()), "difference": float(delta.mean()),
                          "ci95": np.quantile(boot, (.025, .975)).tolist(), "eligible": int(present.sum()),
                          "arm_each_stream": x.mean(axis=1).tolist(), "IL_each_stream": y.mean(axis=1).tolist(),
                          "valid_bootstrap_draws": int(np.count_nonzero(available))}
    return results


def compare(args):
    split, tokens, cases, mapping, sessions, source = cohort(args.scope, args.version)
    fields = score.V2_FIELDS if args.version == "v2.2" else score.V1_FIELDS
    arms = native_rows(args.native, args.arms, split, args.version, tokens)
    controls = archive_rows(args.scope, args.version, args.family)
    read = lambda spec: decode(spec, tokens, cases, mapping, fields)
    groups_or_sessions = list(mapping) if mapping is not None else [sessions[t] for t in tokens]
    if mapping is not None:
        groups_or_sessions = [f"{a}/{b}" for a, b in groups_or_sessions]
    arm, ill = [[read(spec) for spec in configs] for configs in (arms, controls)]
    targets = fields if mapping is None else (*fields, "stage_one", "stage_two")
    stats = contrasts(arm, ill, groups_or_sessions, targets, args.draws, args.seed)
    output = {"status": "PASS", "scope": args.scope, "version": args.version, "units": "fraction", "observations": len(tokens),
              "unit_type": "NAVHARD official mapping group" if mapping else "source recording (cluster bootstrap)",
              "units_count": len(set(groups_or_sessions)), "draws": args.draws, "seed": args.seed,
              "estimand": "shared observations; fixed streams averaged within each side independently; paired percentile bootstrap",
              "sources": source, "arm": arms, "IL": controls, "metrics": stats}
    seal_output(args.output, output)


@lru_cache(maxsize=1)
def original_model():
    return score.read(IL / "resources/MODEL.json")


def legacy_test_prediction(token):
    model = original_model()
    poses, hashes = [], []
    for noise in range(5):
        path = OLD_IL / f"results/official_il/navtest/S{noise}/records/{token}.json"
        content = score.retry(path.read_bytes)
        row = json.loads(content)
        seed = int(score.sha256(f"{token}|20261008|{noise}".encode()).hexdigest()[:8], 16)
        if (row["token"], row["cohort"], row["seed_index"], row["seed"], row["valid"],
                row["checkpoint_sha256"], row["inference_protocol_sha256"]) != (
                token, "navtest", noise, seed, True, model["checkpoint"]["sha256"], model["old_protocol"]["sha256"]):
            raise ValueError(f"Wrong original NAVTEST command lineage at {path}")
        poses.append(row["trajectory"])
        hashes.append(score.sha256(content).hexdigest())
    out = np.asarray(poses, dtype=np.float32)
    if out.shape != (5, 8, 3) or not np.isfinite(out).all():
        raise ValueError(f"Wrong original NAVTEST command shape for {token}")
    return out, hashes


def legacy_prediction(split, token, model_ref):
    if split == "TEST":
        return legacy_test_prediction(token)
    folder = IL / "predictions" / split / token
    source = score.read(folder / "COMPLETE.json")
    if (source["status"], source["population"], source["token"], source["noises"], source["model"], source["original_unmodified_IL"]) != (
            "COMPLETE_NV2_ORIGINAL_IL_PREDICTION", split, token, list(range(5)), model_ref, True):
        raise ValueError(f"Wrong checkpoint, source, or noise roster at {folder}")
    artifact = verify(source["artifact"])
    if artifact != folder / "TRAJECTORIES.npz":
        raise ValueError(f"Unexpected native IL trajectory archive at {folder}")
    expected_type = "fresh_raw_VLM_and_original_IL" if split == "NAVHARD" else "fresh_original_IL_on_verified_frozen_VLM_features"
    if source["source"]["type"] != expected_type:
        raise ValueError(f"Unknown archived IL prefix at {folder}")
    with np.load(artifact, allow_pickle=False) as data:
        out = data["trajectories"]
    if out.shape != (5, 8, 3) or out.dtype != np.float32 or not np.isfinite(out).all():
        raise ValueError(f"Wrong archived command shape at {folder}")
    return out, [source["artifact"]["sha256"]]


def seal_output(path, value):
    if not path.resolve().is_relative_to(score.TASK) or path.exists():
        raise ValueError("Provide a new output path within the task package")
    path.parent.mkdir(parents=True, exist_ok=True)
    score.dump(path, value)


def unpack(args):
    split, tokens, _, _, _, source = cohort(args.scope, "v2.2")
    model = ref(IL / "resources/MODEL.json")
    output = args.output.resolve()
    destinations = [output / f"recogdrive-il-root20261008-S{noise}.npz" for noise in args.noise]
    if not output.is_relative_to(score.TASK) or any(p.exists() for p in [*destinations, output / "inventory.json"]):
        raise ValueError("Provide a new output directory within the task package")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        samples = list(pool.map(lambda t: legacy_prediction(split, t, model), tokens))
    poses = np.stack([p for p, _ in samples])
    specs = []
    for noise, destination in zip(args.noise, destinations, strict=True):
        destination.parent.mkdir(parents=True, exist_ok=True)
        buffer = BytesIO()
        np.savez(buffer, token=np.asarray(tokens), poses=poses[:, noise], interval=0.5,
                 coordinate_system="ego_relative_x_y_heading")
        score.atomic(destination, buffer.getvalue())
        specs.append(dict(ref(destination), name=f"recogdrive-il-root20261008-S{noise}", interval=0.5))
    seal_output(output / "inventory.json", {"status": "PASS", "scope": args.scope,
                "checkpoint": model, "source": source, "policies": specs,
                "trajectory_source_files": dict(zip(tokens, (h for _, h in samples), strict=True))})


def inventory(output):
    model_path = IL / "resources/MODEL.json"
    model = score.read(model_path)
    protocol = verify(model["old_protocol"])
    model_ref = ref(model_path)
    historical_prefix = score.read(protocol)
    if not (model["single_current_front"] and model["S0_S4"] and model["root_seed"] == 20261008 and
            model["checkpoint"]["sha256"] == historical_prefix["official_checkpoint_sha256"]):
        raise ValueError("Inconsistent released-head lineage")
    fresh = REC_CAMERA / "tune-calibration/dlc-joint"
    fresh_test = score.read(fresh / "TEST/protocol.json")
    fresh_tune = score.read(fresh / "TUNE/protocol.json")
    tune_roster = fresh.parent / "roster.json"
    if ref(tune_roster)["sha256"] != fresh_tune["roster_sha256"]:
        raise ValueError("Changed fresh-camera calibration roster")
    calibration = {r["token"] for r in score.read(tune_roster)["rows"]}
    if (fresh_test["source"]["checkpoints"]["il"][1] != model["checkpoint"]["sha256"] or "il" not in fresh_test["heads"] or
            "il" in fresh_tune["heads"] or len(calibration) != 4096):
        raise ValueError("Changed scope of the independent camera-export archive")
    inventory_test = score.read(BASELINES / "navtest-prediction-inventory.json")
    fresh_commands = next(r for r in inventory_test["test_policy_files"] if r["name"] == "recogdrive2b-il-camera-seed20261202")
    fresh_tokens, _ = score.load_predictions(verify(fresh_commands), .5, False)
    policy_coverage = {}
    archives, navtest_dsw_replay = {}, None
    for scope in SCOPES:
        split, tokens, cases, mapping, sessions, source = cohort(scope, "v2.2")
        if split not in archives:
            if split == "TEST":
                counts = []
                for noise in range(5):
                    with os.scandir(OLD_IL / f"results/official_il/navtest/S{noise}/records") as entries:
                        archived = {p.name.removesuffix('.json') for p in entries if p.name.endswith('.json')}
                    if archived != set(cases):
                        raise ValueError(f"Archive token records differ from official {split}/S{noise}")
                    counts.append(len(archived))
                archives[split] = {"original_v1_record_layout": "one JSON record per token and stream", "scenes_per_stream": counts}
                with os.scandir(IL / "predictions/TEST") as entries:
                    navtest_dsw_replay = sum(p.is_dir() for p in entries)
            else:
                with os.scandir(IL / "predictions" / split) as entries:
                    archived = {p.name for p in entries if p.is_dir()}
                if archived != set(cases):
                    raise ValueError(f"Archive token directories differ from official {split}")
                archives[split] = {"layout": "one NPZ per token, five streams", "scenes": len(archived)}
        checked = [tokens[0], tokens[-1]]
        if mapping is not None:
            original, previous = next(iter(mapping))
            checked = [original, previous, *mapping[(original, previous)][0]]
        examples = {token: legacy_prediction(split, token, model_ref)[1] for token in checked}
        if split == "TEST" and set(fresh_tokens) != set(tokens):
            raise ValueError("Fresh-camera commands lack full NAVTEST coverage")
        scores = {ver: archive_rows(scope, ver, "published") for ver in (("v2.2",) if mapping else ("v1.1", "v2.2"))}
        policy_coverage[scope] = {"tokens": len(tokens), "source_recordings": len({sessions[t] for t in tokens}) if sessions else None,
                                  "mapping_groups": len(mapping) if mapping else None, "source": source,
                                  "original_candidate_shape_per_token": [5, 8, 3], "command_interval_seconds": .5,
                                  "unpack_sample_verified_sha256": examples, "archived_native_scores": scores,
                                  "tune_fresh_camera_roster_overlap": len(set(tokens) & calibration) if split == "TUNE" else None,
                                  "historical_il_prefix": "frozen front-camera VLM feature cache" if split != "NAVHARD" else
                                  "raw CAM_F0 and original head feature encoder"}
    seal_output(output, {"status": "PASS", "checkpoint": model["checkpoint"], "original_root_seed": model["root_seed"],
                "original_seed_protocol": ref(protocol), "original_model_receipt": model_ref,
                "original_v2_inference_code": ref(score.V2 / "frozen_code/r031/nv2_il_model.py"),
                "shared_released_VLM_weight_sha256": historical_prefix["vlm_sha256"]["model.safetensors"],
                "original_prediction_directory_token_coverage": archives, "navtest_v2_gpu_replay_gate_command_dirs": navtest_dsw_replay,
                "scopes": policy_coverage,
                "fresh_camera_navtest": {"protocol": ref(fresh / "TEST/protocol.json"), "commands": fresh_commands,
                    "scores": {v: archive_rows("navtest", v, "fresh-camera") for v in ("v1.1", "v2.2")}},
                "fresh_camera_tune": {"protocol": ref(fresh / "TUNE/protocol.json"), "roster": ref(tune_roster), "heads": fresh_tune["heads"]},
                "target_project_prefix_code": ref(score.TASK / "src/vlm_prefix.py"),
                "target_project_input_manifest_code": ref(score.TASK / "src/vlm_extract.py")})


if __name__ == "__main__":
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--scope", choices=SCOPES, required=True)
    common.add_argument("--output", type=Path, required=True)
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_subparsers(dest="mode", required=True)
    comparison = mode.add_parser("compare", parents=[common])
    comparison.add_argument("--version", choices=("v1.1", "v2.2"), required=True)
    comparison.add_argument("--family", choices=("published", "fresh-camera"), required=True)
    comparison.add_argument("--native", type=Path, required=True)
    comparison.add_argument("--arms", nargs="+", required=True)
    comparison.add_argument("--draws", type=int, default=4000)
    comparison.add_argument("--seed", type=int, default=20261202)
    extract = mode.add_parser("unpack", parents=[common])
    extract.add_argument("--noise", type=int, nargs="+", choices=range(5), required=True)
    extract.add_argument("--workers", type=int, default=4)
    inspect = mode.add_parser("inventory")
    inspect.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.mode == "compare" and 100 <= args.draws <= 100000:
        compare(args)
    elif args.mode == "unpack" and 1 <= args.workers <= 24 and len(args.noise) == len(set(args.noise)):
        unpack(args)
    elif args.mode == "inventory":
        inventory(args.output)
    else:
        cli.error("Use 100–100000 bootstrap draws or 1–24 I/O workers and distinct noises")
