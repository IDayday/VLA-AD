"""Replay frozen policies on official public observations; raw files stay in the loader."""

import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from credit_inertia import CACHE, DATA, DEV, PLAN, SPECS, identity, metadata, publish, read, shift
from credit_inertia_agentinput import FIXED_LIDAR_TO_EGO, model_inputs
from credit_inertia_formal_data import CONFIRM, HARD, TEST_ROWS, frame_window, locked, population, vehicle_schedule
from credit_inertia_history import history_from_three, target_tokens
from tracking_geometry import RUNTIME_PATHS, activate_runtime


BASE = CACHE.parent / "agentinput-inertia-v1"
SCOPES = ("TRAIN-fixture", "TRAIN-audit", "TUNE-dev", "TUNE-confirmation", "TEST", "NAVHARD")


def requests(scope):
    if scope in ("TRAIN-fixture", "TRAIN-audit", "TUNE-dev"):
        index = metadata(scope)
        return [index[token] for token in target_tokens(scope)]
    return population(scope)


def load_request(row):
    """Use the pinned AgentInput factory and remove path metadata from the camera objects."""
    from navsim.common.dataclasses import AgentInput, SensorConfig

    _, frames = frame_window(row)
    root = Path(row["sensor_root"])
    current = frames[-1]["cams"].get("CAM_F0") or {}
    previous = frames[-2]["cams"].get("CAM_F0") or {}
    if not current.get("data_path") or not (root / current["data_path"]).is_file():
        raise FileNotFoundError(f"No current front image for {row['token']}")
    previous_exists = bool(previous.get("data_path") and (root / previous["data_path"]).is_file())
    sensor = SensorConfig.build_no_sensors()
    sensor.cam_f0 = [2, 3] if previous_exists else [3]
    # The official loader expects its eight metadata keys even if a sensor is disabled.
    from navsim.common.dataclasses import Cameras

    supplied = [{**tick, "cams": {**{field.upper(): {} for field in Cameras.__dataclass_fields__}, **tick["cams"]}}
                for tick in frames]
    typed = AgentInput.from_scene_dict_list(supplied, root, 4, sensor)
    for cameras in typed.cameras:
        for field in Cameras.__dataclass_fields__:
            getattr(cameras, field).camera_path = None
    return typed, frames


def metadata_audit(row, frames, current, earlier):
    """Measure original-window differences offline; the policy never uses these values."""
    from vlm_prefix import observations, question

    ticks, formal_old_clock = vehicle_schedule(row, frames)
    dev_old_clock = bool(shift(ticks[-3], ticks[-2]) and shift(ticks[-2], ticks[-1]))
    gaps = np.diff([tick.clock_us for tick in ticks])
    rig = np.stack([np.asarray(frame["lidar2ego"], dtype=np.float64) for frame in frames[-2:]])
    rig_exact = (rig == FIXED_LIDAR_TO_EGO).all(axis=(1, 2))
    error = np.abs(rig - FIXED_LIDAR_TO_EGO).max(axis=(1, 2))

    def prompt_changed(raw, ours):
        a, b, _ = observations(raw)
        c, d, _ = observations(ours.history)
        return question(a, b) != question(c, d)

    return (ticks[-2].token, formal_old_clock, dev_old_clock, gaps, rig_exact, error,
            prompt_changed(frames, current), earlier is not None and prompt_changed(history_from_three(frames[:3]), earlier))


def pack(file, **arrays):
    temp = file.with_suffix(".pending.npz")
    np.savez(temp, **arrays)
    temp.replace(file)


def load_arrays(file):
    with np.load(file, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def contract(scope):
    model = read(PLAN)
    if model["frozen_specs"] != identity(SPECS):
        raise ValueError("The frozen K64 specification changed")
    manifests = {"TRAIN-fixture": PLAN, "TRAIN-audit": PLAN, "TUNE-dev": DEV,
                 "TUNE-confirmation": CONFIRM, "TEST": TEST_ROWS, "NAVHARD": HARD}
    return {"scope": scope, "policy": model["model"]["name"], "spec_sha256": identity(SPECS),
            "manifest_sha256": identity(manifests[scope]), "datasource_sha256": identity(DATA),
            "input_source_sha256": identity(Path(__file__).with_name("credit_inertia_agentinput.py")),
            "export_source_sha256": identity(Path(__file__)),
            "agentinput_source_sha256": identity(RUNTIME_PATHS["v2.2"][0] / "navsim/common/dataclasses.py"),
            "fixed_rig": FIXED_LIDAR_TO_EGO.tolist(), "history_seconds": .5, "command_seconds": .1,
            "ego_frame": "official request-local rear axle SE2", "history": "four official observed slots",
            "reads_raw_identity_or_clock_in_policy": False, "depends_on_any_scoring_output": False}


def infer(rows, args, expected):
    import torch
    from policy_credit_features import encode
    from spatial_vlm import SpatialEncoder
    from spatial_vlm_formal import FrozenSpatialPolicy
    from spatial_vlm_head import SpatialFrame
    from vlm_prefix import ReCogDrivePrefix, configure_runtime

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    activate_runtime("v2.2", BASE / "runtime")
    configure_runtime(BASE / "runtime")
    indices = np.array_split(np.arange(len(rows)), args.world)[args.rank]
    target = args.directory / "current" / f"rank-{args.rank:02d}"
    target.mkdir(parents=True, exist_ok=True)
    rank_spec = {**expected, "world": args.world, "rank": args.rank, "indices": indices.tolist()}
    proof = target / "PASS.json"
    filenames = ("menu.npz", "observed.npz", "audit.npz", "features.npy")
    if proof.is_file():
        rc = read(proof)
        if rc["contract"] != rank_spec or any(rc["sha256"][name] != identity(target / name) for name in filenames):
            raise ValueError(f"Stored rank differs from the registered official input {target}")
        return
    device = torch.device("cuda:0")
    prefix = ReCogDrivePrefix(str(device))
    spatial = SpatialEncoder(str(device))
    policy = FrozenSpatialPolicy(read(PLAN)["model"], device)
    hidden = np.lib.format.open_memmap(target / "features.pending.npy", mode="w+", dtype=np.float16,
                                       shape=(len(indices), 64, 588))
    local_states, diagnostics, previous_ids, candidates, scores, chosen = [], [], [], [], [], []

    def encode_view(entry):
        language = prefix.encode(entry.rgb, entry.history)
        image, _ = spatial.encode(entry.rgb)
        return language["prefix"], image, entry.calibration, language["aux"]

    def to_batch(values):
        tensors = [torch.as_tensor(np.stack(value), device=device) for value in zip(*values, strict=True)]
        return SpatialFrame(*tensors[:3]), tensors[3]

    for start in range(0, len(indices), 16):
        now, previous, previous_subindices = [], [], []
        for ix in indices[start:start + 16]:
            row = rows[ix]
            typed, raw = load_request(row)
            current, before, local = model_inputs(typed)
            local_states.append(local)
            now.append(encode_view(current))
            diagnostics.append(metadata_audit(row, raw, current, before))
            if before is not None:
                previous_subindices.append(len(previous_ids))
                previous.append(encode_view(before))
            previous_ids.append(-1)
        current_frame, state = to_batch(now)
        ids, base, representation, action = encode(policy, current_frame, state)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            if start == 0:
                original, original_menu = policy.decide(current_frame, state)
                if not torch.equal(action, original) or not torch.equal(ids, original_menu):
                    raise ValueError("Reading features changed the frozen current decision")
            if previous:
                before_frame, before_state = to_batch(previous)
                old, old_menu = policy.decide(before_frame, before_state)
                if old_menu.shape != (len(previous), 64) or not (old[:, None] == old_menu).any(1).all():
                    raise ValueError("Earlier VLA selection escaped its own K64")
                for at, earlier_id in zip(previous_subindices, old.cpu().numpy(), strict=True):
                    previous_ids[at] = int(earlier_id)
        hidden[start:start + len(now)] = representation.cpu().numpy()
        candidates.extend(ids.cpu().numpy())
        scores.extend(base.cpu().numpy())
        chosen.extend(action.cpu().numpy())
    hidden.flush()
    del hidden
    (target / "features.pending.npy").replace(target / "features.npy")
    tokens = np.array([rows[ix]["token"] for ix in indices])
    references, official_clock, dev_clock, elapsed, rig, rig_error, current_prompt, previous_prompt = zip(*diagnostics, strict=True)
    pack(target / "menu.npz", token=tokens, indices=indices, ids=np.asarray(candidates, dtype=np.int16),
         base=np.asarray(scores, dtype=np.float32), chosen=np.asarray(chosen, dtype=np.int16))
    pack(target / "observed.npz", token=tokens, indices=indices, local=np.stack(local_states),
         previous_action_id=np.asarray(previous_ids, dtype=np.int16),
         previous_token=np.where(np.array(previous_ids) >= 0, references, ""))
    pack(target / "audit.npz", token=tokens, indices=indices, raw_formal_clock_valid=official_clock,
         raw_dev_clock_valid=dev_clock, raw_elapsed_us=elapsed, rig_is_identity=rig, rig_abs_error=rig_error,
         current_prompt_differs=current_prompt, previous_prompt_differs=previous_prompt)
    checksums = {name: identity(target / name) for name in filenames}
    publish(proof, {"status": "PASS", "identity": rank_spec, "contract": rank_spec, "rows": len(indices),
                    "sha256": checksums, "menu_sha256": checksums["menu.npz"],
                    "feature_bytes": (target / "features.npy").stat().st_size,
                    "standard_model_replays": min(16, len(indices))})


def combine(rows, args, expected):
    partitions = np.array_split(np.arange(len(rows)), args.world)
    merged = {}
    for file in ("menu.npz", "observed.npz", "audit.npz"):
        pieces = []
        for rank in range(args.world):
            target = args.directory / "current" / f"rank-{rank:02d}"
            rc = read(target / "PASS.json")
            spec = {**expected, "world": args.world, "rank": rank, "indices": partitions[rank].tolist()}
            if rc["status"] != "PASS" or rc["contract"] != spec or rc["sha256"][file] != identity(target / file):
                raise ValueError(f"Rank {rank} has no accepted {file}")
            pieces.append(load_arrays(target / file))
        whole = {key: np.concatenate([item[key] for item in pieces]) for key in pieces[0]}
        if whole["token"].tolist() != [row["token"] for row in rows] or not np.array_equal(whole["indices"], np.arange(len(rows))):
            raise ValueError("Merged experiment does not exactly cover the registered requests")
        merged[file] = whole
    observed, audits = [merged[name] for name in ("observed.npz", "audit.npz")]
    obs = args.directory / "observation"
    obs.mkdir(exist_ok=True)
    current = args.directory / "current"
    pack(obs / "observed.npz", **observed)
    pack(obs / "audit.npz", **audits)
    prior = observed["previous_action_id"] >= 0
    if not audits["rig_is_identity"][:, 1].all() or not audits["rig_is_identity"][prior, 0].all():
        raise ValueError("Existing model expects an identity lidar→ego mapping; a participating frame has different calibration")
    selected_rig = np.ones_like(audits["rig_is_identity"])
    selected_rig[:, 0] = prior
    pack(current / "menu.npz", **merged["menu.npz"])
    publish(current / "PASS.json", {"status": "PASS", "panel": args.scope, "observations": len(rows),
            "world": args.world, "split_spec": identity(PLAN), "menu_sha256": identity(current / "menu.npz"),
            "contains_outcomes": False, "protocol": "official AgentInput"})
    publish(obs / "PASS.json", {"status": "PASS", "contract": expected, "rows": len(rows),
            "current_menu_sha256": identity(current / "menu.npz"), "source_sha256": identity(obs / "observed.npz"),
            "audit_sha256": identity(obs / "audit.npz"), "previous_front_available": int(prior.sum()),
            "identity_rig_images": int((audits["rig_is_identity"] & selected_rig).sum()),
            "rig_max_absolute_error": float(audits["rig_abs_error"][selected_rig].max()),
            "raw_discrete_intervals_us": {str(k): v for k, v in Counter(audits["raw_elapsed_us"].ravel()).items()},
            "raw_intervals_audit_only": True, "current_prompt_differs": int(audits["current_prompt_differs"].sum()),
            "previous_prompt_differs": int(audits["previous_prompt_differs"].sum())})


def launch(rows, args, expected):
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    if len(devices) != args.world or len(set(devices)) != len(devices):
        raise ValueError("Unexpected GPU assignment")
    args.directory.mkdir(parents=True, exist_ok=True)
    jobs = []
    for rank, device in enumerate(devices):
        logfile = (args.directory / f"rank-{rank:02d}.log").open("a")
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:], "--rank", str(rank)]
        jobs.append((subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": device},
                                      stdout=logfile, stderr=subprocess.STDOUT), logfile))
    failed = []
    for proc, logfile in jobs:
        failed.append(proc.wait())
        logfile.close()
    if any(failed):
        raise RuntimeError(f"Official observation processing failed by rank {failed}")
    combine(rows, args, expected)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope", required=True, choices=SCOPES)
    p.add_argument("--world", type=int, default=16)
    p.add_argument("--rank", type=int)
    args = p.parse_args()
    if args.world != (1 if args.scope == "TRAIN-fixture" else 16):
        p.error("Use one GPU for the DSW fixture, sixteen for registered DLC panels")
    args.directory = BASE / args.scope
    if args.scope in ("TUNE-confirmation", "TEST", "NAVHARD"):
        locked()
    rows = requests(args.scope)
    expected = contract(args.scope)
    if args.rank is None:
        launch(rows, args, expected)
    else:
        infer(rows, args, expected)
