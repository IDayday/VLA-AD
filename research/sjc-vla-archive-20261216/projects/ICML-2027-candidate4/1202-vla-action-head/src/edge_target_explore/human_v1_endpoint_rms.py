"""Re-score the single constant adjustment whose positional RMS matches endpoint A."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from anchor_explore import TASK, digest, read, unchanged, validated_score
from bc_expand import array, atomic_file, bind
from human_endpoint_actor import EndpointForward
from human_v1_endpoint_transfer import ARMS, HOME as PRIOR, PACKAGE, physical_bank
from human_v2_reactive import score_paths
from human_v2_reactive_paired import verify_per_scene
from navhard_selector_actor import checked
from navhard_selector_fit import intervals

HOME = TASK / "runtime/edge-target-explore/human-v1-endpoint-equal-rms"
LOCK = HOME / "frozen.json"
ARM = "human-v1-e10-matched-planar-rms-constant"
PLAN = TASK / "research/edge-human-v1-endpoint-equal-rms.md"
PROGRAM = Path(__file__).resolve()
METRICS = ("score", "ego_progress", "drivable_area_compliance", "no_at_fault_collisions", "time_to_collision_within_bound")


def freeze():
    official = PRIOR / "v1-accepted.json"
    known = read(official)
    source = {k: bind(PRIOR / k / "source-accepted.json") for k in ("B", "C")}
    a = {"plan": bind(PLAN), "program": bind(PROGRAM), "observed_before_design": bind(official),
         "source_panel": source, "physical_command_paths": {k: known["scores"][k]["prediction"] for k in ARMS},
         "only_one_comparator": ARM, "registered_source_then_eval": True, "only_v1_complete": True}
    unchanged(LOCK, a)
    return a


def rms(diff):
    return np.sqrt(np.mean(np.sum(diff * diff, axis=-1), axis=-1))


def shortest(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def controlled(h, original, endpoint):
    if h.shape != original.shape or h.shape != endpoint.shape or h.ndim != 3 or h.shape[1:] != (8, 3):
        raise ValueError("Expected exactly matched eight-point rear-axle commands")
    base, constant, tapered = (p.astype(np.float64) for p in (h, original, endpoint))
    delta = constant - base
    den = rms(delta[..., :2])
    target = rms((tapered - base)[..., :2])
    if np.any(target[den == 0.] != 0.):
        raise ValueError("A zero original displacement cannot produce a nonzero tapered spatial change")
    gain = np.divide(target, den, out=np.zeros_like(target), where=den > 0.)
    xy = base[..., :2] + gain[:, None, None] * delta[..., :2]
    theta = shortest(base[..., 2] + gain[:, None] * shortest(delta[..., 2]))
    result = np.concatenate((xy, theta[..., None]), axis=-1).astype(np.float32)
    result[gain == 0.] = h[gain == 0.]
    projected = result.astype(np.float64)
    achieved = rms((projected - base)[..., :2])
    error = achieved - target
    cast = rms(projected[..., :2] - xy)
    if not np.isfinite(result).all() or np.any(np.abs(error) > cast + 1e-12):
        raise ValueError("Physical planar RMS disagrees beyond its measured float32 rounding envelope")
    return result, {"gain": gain, "constant_rms": den, "target_rms": target, "actual_rms": achieved, "error": error, "cast_rounding_rms": cast}


def geometry(base, old, end, executed, telemetry):
    physical = {}
    for arm, array in (("constant", old), ("endpoint", end), ("equal_rms", executed)):
        shift = array.astype(np.float64) - base.astype(np.float64)
        yaw = shortest(shift[..., 2])
        physical[arm] = {"per_waypoint_xy_q05_q50_q95_q100_m": np.quantile(np.linalg.norm(shift[..., :2], axis=-1), [.05, .5, .95, 1.], axis=0).tolist(),
                         "per_waypoint_heading_abs_q05_q50_q95_q100_rad": np.quantile(np.abs(yaw), [.05, .5, .95, 1.], axis=0).tolist(),
                         "heading_RMS_q00_q50_q95_q100_rad": np.quantile(np.sqrt(np.mean(yaw*yaw, axis=1)), [0., .5, .95, 1.]).tolist(),
                         "trajectory_x_y_absolute_max_m": np.abs(shift[..., :2]).max(axis=(0, 1)).tolist(),
                         "terminal_xy_q50_q95_q100_m": np.quantile(np.linalg.norm(shift[:, -1, :2], axis=-1), [.5, .95, 1.]).tolist()}
    stats = {name: np.quantile(data, [0., .05, .5, .95, 1.]).tolist() for name, data in telemetry.items()}
    return {"physical_changes_relative_to_hard": physical, "numerical_q00_q05_q50_q95_q100": stats,
            "denominator_zero_observations": int((telemetry["constant_rms"] == 0.).sum()),
            "maximum_actual_RMS_absolute_error_m": float(np.abs(telemetry["error"]).max())}


def reference_tokens(tokens):
    entry = freeze()
    previous = [read(checked(entry["physical_command_paths"][k])) for k in ARMS]
    return np.array([[row[token] for row in previous] for token in tokens], np.float32)


def smoke():
    assets = read(PRIOR / "frozen.json")["shared_numeric_assets"]
    model = EndpointForward(assets)
    torch.set_num_threads(1)
    source = PACKAGE.parent / "edge-g2-94-92/example-features.npz"
    with np.load(source, allow_pickle=False) as d:
        tokens = d["tokens"].tolist()
        true = reference_tokens(tokens)
        z, q, aux = (torch.from_numpy(d[k]) for k in ("z", "query", "aux"))
        result = np.concatenate([physical_bank(model, z[i:i + 1], q[i:i + 1], aux[i:i + 1]) for i in range(len(z))])
        if not np.array_equal(result[:, :3].view(np.uint32), true.view(np.uint32)):
            raise ValueError("True feature replay changed one of the issued original trajectories")
    base, c, e = true.transpose(1, 0, 2, 3)
    new, observation = controlled(base, c, e)
    unchanged(HOME / "real-fixture.json", {"signed_feature_fixture": bind(source), "paired_original_physically_bitwise": len(tokens),
              "matched_geometry": geometry(base, c, e, new, observation), "frozen": bind(LOCK)})


def source(role):
    config = freeze()
    manifest = checked(config["source_panel"][role])
    prior = PRIOR / role
    export = read(prior / "exports.json")
    old_native = checked(read(manifest)["native"])
    evidence = read(old_native)
    positions = np.load(checked({"path": str(old_native.parent / "metrics.npy"), "sha256": evidence["files_sha256"]["metrics.npy"]}), allow_pickle=False)
    with np.load(checked(export["human_ground_truth_and_native_order"]), allow_pickle=False) as d:
        tokens, plans, logs = (d[k] for k in ("tokens", "plans", "recordings"))
    h, c, e = plans.transpose(1, 0, 2, 3)
    new, fitting = controlled(h, c, e)
    home = HOME / role
    home.mkdir(parents=True, exist_ok=True)
    inputs = home / "physical-command.npz"
    atomic_file(inputs, lambda f: np.savez(f, tokens=tokens, poses=new[:, None], candidate_ids=np.zeros((len(tokens), 1), dtype=np.int64)))
    target = home / "native-v1"
    if not target.is_dir():
        with TemporaryDirectory(dir=home) as tmp:
            draft = Path(tmp) / "native"
            subprocess.run([sys.executable, "-Bu", "src/score_candidates.py", "--protocol", "v1", "--split", "TRAIN",
                            "--input", str(inputs), "--workers", "8", "--batch-size", "1", "--verify-per-scene", "1",
                            "--output", str(draft)], cwd=TASK, check=True)
            draft.rename(target)
    receipt = read(target / "complete.json")
    raw = target / "metrics.npy"
    native_tokens = np.load(target / "tokens.npy", allow_pickle=False)
    inherited_tokens = np.load(old_native.parent / "tokens.npy", allow_pickle=False)
    if (not np.array_equal(tokens, native_tokens) or not np.array_equal(inherited_tokens, native_tokens) or len(tokens) != 256
            or receipt["input_sha256"] != digest(inputs) or receipt["verified"] != 256 or receipt["files_sha256"]["metrics.npy"] != digest(raw)
            or receipt["metric_names"] != evidence["metric_names"]):
        raise ValueError("Source v1 does not use identical real training observation and score definitions")
    value = np.load(raw, allow_pickle=False)
    pairs = {}
    for name in METRICS:
        col = receipt["metric_names"].index(name)
        pairs[name] = {"equal_rms": float(100 * value[:, 0, col].mean()), "endpoint": float(100 * positions[:, 2, col].mean()),
                       "endpoint_minus_equal_rms": intervals(100 * (positions[:, 2, col] - value[:, 0, col]), logs)}
    unchanged(home / "source-accepted.json", {"native": bind(target / "complete.json"), "earlier_source_native": bind(old_native),
              "exact_same_frames": 256, "source_recordings": len(set(logs)), "statistics": pairs, "geometry": geometry(h, c, e, new, fitting)})
    print(role, pairs["score"], flush=True)


def target_export():
    freeze()
    tokens = array("TEST", "token").astype(str).tolist()
    if len(set(tokens)) != 12146:
        raise ValueError("The complete native v1 rating population is required")
    h, c, e = reference_tokens(tokens).transpose(1, 0, 2, 3)
    new, stats = controlled(h, c, e)
    forecast = HOME / "TEST" / (ARM + ".json")
    unchanged(forecast, dict(zip(tokens, new.tolist(), strict=True)))
    rows = HOME / "TEST" / "actual-rms-by-observation.npz"
    atomic_file(rows, lambda f: np.savez(f, tokens=tokens, **stats))
    unchanged(HOME / "TEST/exports.json", {"forecast": bind(forecast), "real_spatial_audit": bind(rows), "frames": len(tokens),
              "geometry": geometry(h, c, e, new, stats), "frozen": bind(LOCK)})


def official():
    archived = read(PRIOR / "v1-accepted.json")
    est = read(HOME / "TEST/exports.json")
    folder = HOME / "TEST/v1"
    score_paths("TEST", "v1", folder, {ARM: est["forecast"]})
    v1 = bind(folder / "complete.json")
    endpoint = archived["scores"][ARMS[2]]
    original = {"path": endpoint["native_receipt"], "sha256": endpoint["native_receipt_sha256"]}
    tokens = array("TEST", "token").astype(str)
    recordings = array("TEST", "session").astype(str)
    if (len(tokens), len(set(tokens)), len(set(recordings))) != (12146, 12146, 44):
        raise ValueError("Wrong real source-recording grouping for native v1")
    scores, pair_rows, differences = {}, {}, {}
    for arm, ref, forecast in ((ARMS[2], original, endpoint["prediction"]), (ARM, v1, est["forecast"])):
        _, item, table, rows = verify_per_scene(ref, arm, "v1")
        result = validated_score(checked(ref), arm, forecast["sha256"], "v1")
        if not table.index.is_unique or set(table.index) != set(tokens) or not np.isclose(table.loc[tokens,"score"].mean()*100, item["value"], atol=1e-8, rtol=0):
            raise ValueError("Each scored formal lock must match the exact native request population")
        scores[arm] = {**result, "prediction": forecast, "native_rows": rows}
        pair_rows[arm] = 100 * table.loc[tokens, list(METRICS)]
    for field in METRICS:
        differences[field] = intervals(pair_rows[ARMS[2]][field].to_numpy() - pair_rows[ARM][field].to_numpy(), recordings)
    unchanged(HOME / "v1-accepted.json", {"registered_after_nominal_amount_result": bind(LOCK), "scores": scores,
              "endpoint_minus_equal_actual_planar_RMS": differences, "real_held_frames": len(tokens), "recordings": len(set(recordings)),
              "physically_matched_RMS": est, "source": {k: bind(HOME / k / "source-accepted.json") for k in ("B", "C")},
              "no_other_benchmarks_this_comparator": True})
    print({k: v["value"] for k, v in scores.items()}, differences, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("smoke", "source", "export", "official"))
    p.add_argument("--role", choices=("B", "C"))
    opt = p.parse_args()
    if opt.step == "source":
        source(opt.role)
    else:
        {"smoke": smoke, "export": target_export, "official": official}[opt.step]()
