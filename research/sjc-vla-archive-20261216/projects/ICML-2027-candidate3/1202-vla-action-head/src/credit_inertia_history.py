"""Re-run the frozen VLA at t−0.5s using only the current observation's allowed history."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from credit_inertia import CACHE, DEV, PLAN, SPECS, identity, metadata, observation, publish, raw_log, read, shift


EGO_FIELDS = ("ego2global_translation", "ego2global_rotation", "ego_dynamic_state", "driving_command")


def history_from_three(frames):
    """Fill the unavailable first slot with constant delta from the two earliest supplied states."""
    a, b, c = [{name: frame[name] for name in EGO_FIELDS} for frame in frames]
    from vlm_prefix import relative_poses

    # Quaternion construction preserves the observed 3D orientation offset, including roll and pitch.
    from pyquaternion import Quaternion

    qa, qb = Quaternion(*a["ego2global_rotation"]), Quaternion(*b["ego2global_rotation"])
    back = qa * qb.inverse * qa
    xa, xb = (np.asarray(frame["ego2global_translation"], dtype=np.float64) for frame in (a, b))
    old = {**a, "ego2global_translation": (2 * xa - xb).tolist(),
           "ego2global_rotation": back.elements.tolist()}
    if not np.isfinite(relative_poses((old, a, b, c), -1)).all():
        raise ValueError("The observable history extrapolation yielded invalid SE2")
    return old, a, b, c


def context(row):
    from spatial_vlm import observed_camera

    index = row["frame_index"]
    visible = raw_log(row["raw_path"])[index - 3:index + 1]
    if len(visible) != 4 or visible[-1]["token"] != row["token"] or any(
        frame["log_name"] != row["log_name"] for frame in visible
    ):
        raise ValueError("Past-observation input escaped the authorized four-frame window")
    previous, current = (observation(frame, row["session"]) for frame in visible[-2:])
    valid = shift(previous, current) and shift(observation(visible[-3], row["session"]), previous)
    if not valid:
        return previous.token, None, None, None
    camera, calibration = observed_camera({**row, "token": previous.token, "frame_index": index - 1})
    return previous.token, camera, calibration, history_from_three(visible[:3])


def target_tokens(scope):
    if scope == "TRAIN-fixture":
        with np.load(CACHE.parent / "policy-credit-v1/fixture/menu.npz", allow_pickle=False) as data:
            return data["token"].tolist()[:4]
    if scope == "TRAIN-audit":
        rows = read(PLAN)["rows"]
        eligible = [b for a, b in zip(rows[:-1], rows[1:], strict=True)
                    if b["part"] == "val" and a["block"] == b["block"] and a["frame_index"] + 1 == b["frame_index"]]
        ordered = sorted(eligible, key=lambda row: hashlib.sha256(("inertia-history-audit-01/" + row["token"]).encode()).digest())
        first = {}
        for row in ordered:
            first.setdefault(row["session"], row["token"])
        priority = set(first.values())
        return (list(first.values()) + [row["token"] for row in ordered if row["token"] not in priority])[:128]
    return read(DEV)["tokens"]


def work(args):
    import torch
    from spatial_vlm import SpatialEncoder
    from spatial_vlm_formal import FrozenSpatialPolicy
    from spatial_vlm_head import SpatialFrame
    from vlm_prefix import ReCogDrivePrefix, configure_runtime

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    configure_runtime(CACHE / "previous-vlm-runtime")
    tokens = target_tokens(args.scope)
    data = metadata(args.scope)
    indices = np.array_split(np.arange(len(tokens)), args.world)[args.rank]
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"rank-{args.rank:02d}.npz"
    proof = path.with_suffix(".json")
    expected = {"scope": args.scope, "rank": args.rank, "world": args.world,
                "policy_specs_sha256": identity(SPECS), "indices": indices.tolist(),
                "code_sha256": identity(Path(__file__))}
    if proof.is_file():
        if read(proof) != {"status": "PASS", "rows": len(indices), "sha256": identity(path), "input": expected}:
            raise ValueError("Previous-observation receipt is bound to different inputs")
        return
    device = torch.device("cuda:0")
    prior_encoder = ReCogDrivePrefix(str(device))
    spatial = SpatialEncoder(str(device))
    model = FrozenSpatialPolicy(read(PLAN)["model"], device)
    predicted, previous_tokens = [], []
    for offset in range(0, len(indices), 16):
        pending, prefix, grid, camera, aux = [], [], [], [], []
        for index in indices[offset:offset+16]:
            token, image, calibration, frames = context(data[tokens[index]])
            previous_tokens.append(token)
            predicted.append(-1)
            if image is not None:
                output = prior_encoder.encode(image, frames)
                visual, _ = spatial.encode(image)
                pending.append(len(predicted) - 1)
                prefix.append(output["prefix"])
                aux.append(output["aux"])
                grid.append(visual)
                camera.append(calibration)
        if pending:
            p, g, c, a = [torch.as_tensor(np.stack(v), device=device) for v in (prefix, grid, camera, aux)]
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                action, menu = model.decide(SpatialFrame(p, g, c), a)
            if menu.shape != (len(pending), 64) or not (action[:, None] == menu).any(dim=1).all():
                raise ValueError("The prior policy left its own original K64 menu")
            for i, item in zip(pending, action.cpu().numpy(), strict=True):
                predicted[i] = int(item)
    np.savez_compressed(path, token=np.array(tokens)[indices], previous_token=np.asarray(previous_tokens),
                        action_id=np.asarray(predicted, dtype=np.int16), index=indices)
    publish(proof, {"status": "PASS", "rows": len(indices), "sha256": identity(path), "input": expected})


def launch(args):
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    if len(devices) != args.world or len(set(devices)) != args.world:
        raise ValueError("Different GPU allocation than the requested history reconstruction")
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = []
    for rank, device in enumerate(devices):
        file = (args.output / f"worker-{rank:02d}.log").open("a")
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:], "--rank", str(rank)]
        jobs.append((subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": device}, stdout=file,
                                      stderr=subprocess.STDOUT), file))
    codes = []
    for proc, log in jobs:
        codes.append(proc.wait())
        log.close()
    if any(codes):
        raise RuntimeError(f"Previous-observation inference failed by rank: {codes}")
    arrays = []
    for rank in range(args.world):
        file = args.output / f"rank-{rank:02d}.npz"
        if read(file.with_suffix(".json"))["sha256"] != identity(file):
            raise ValueError("Changed prior-observation output identity")
        with np.load(file, allow_pickle=False) as decoded:
            arrays.append({key: decoded[key] for key in decoded.files})
    merged = {key: np.concatenate([a[key] for a in arrays]) for key in arrays[0]}
    tokens = target_tokens(args.scope)
    if merged["token"].tolist() != tokens or not np.array_equal(merged["index"], np.arange(len(tokens))):
        raise ValueError("Incorrect correspondence to current query panel")
    output = args.output / "previous.npz"
    np.savez_compressed(output, **merged)
    publish(args.output / "PASS.json", {
        "status": "PASS", "scope": args.scope, "sha256": identity(output), "observations": len(tokens),
        "actual_priors": int((merged["action_id"] >= 0).sum()), "world": args.world,
        "uses_older_than_current_history": False, "oldest_slot": "SE3 constant pose difference from first two visible ticks",
        "camera": "CAM_F0 from allowed t−0.5s observation", "policy_specs_sha256": identity(SPECS),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", required=True, choices=("TRAIN-fixture", "TRAIN-audit", "TUNE-dev"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--world", type=int, required=True)
    parser.add_argument("--rank", type=int)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if not args.output.is_relative_to(CACHE) or args.world not in (1, 16) or (args.world == 1) != (
            args.scope == "TRAIN-fixture"):
        parser.error("Use one GPU on TRAIN-fixture and sixteen GPUs on the frozen TUNE-dev panel")
    if args.rank is None:
        launch(args)
    else:
        work(args)
