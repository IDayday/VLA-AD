"""Run frozen G2 heads and native expert on exactly the same causal WOD observations."""

import argparse
from bisect import bisect_right
from hashlib import sha256
from pathlib import Path
import os
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

from common import (ARMS, BATCH, CACHE, FREEZE, FRONT, HERE, MOTION_ARMS, OUT, REVIEW, RUNTIME,
                    SEED, SIDE, TASK, TEAM, bind, once, read, sha)

sys.path[:0] = [str(TASK / "src/edge_backbone"), str(TASK / "src")]
from edge_full_support.calibrate import ROOT as SUPPORT, checkpoint, model_from_weights
from sft_contract import OPTICS, sft_identity

AUX = TASK / "runtime/edge-scale-support"
HEAD_SEED = 271011
CAMERAS = {0: "camera_cross_left_120fov", 1: "camera_front_wide_120fov",
           2: "camera_cross_right_120fov", 3: "camera_rear_left_70fov",
           5: "camera_rear_right_70fov", 6: "camera_front_tele_30fov"}
COMMAND = {"GO_LEFT": 0, "GO_STRAIGHT": 1, "GO_RIGHT": 2, "UNKNOWN": 3}


def digest(value):
    if isinstance(value, torch.Tensor):
        value = value.contiguous().view(torch.uint8).numpy()
    value = np.ascontiguousarray(value)
    return sha256(value.tobytes()).hexdigest()


def heads(config):
    models = {arm: model_from_weights(Path(entry["path"]), entry["sha256"])
              for arm, entry in config["heads"].items()}
    state = models["original"].state_dict()
    for arm, model in models.items():
        other = model.state_dict()
        if (list(other) != list(state) or
                any(not torch.equal(tensor, other[key]) for key, tensor in state.items()
                    if not key.startswith("value."))):
            raise ValueError(f"Frozen generator parameters differ in {arm}")
    return models


def freeze():
    original = SUPPORT / "design/freeze.json"
    selection = read(original)
    if selection["method"] != "native-soft-mix" or selection["seed"] != HEAD_SEED:
        raise ValueError("Frozen primary differs from the paper")
    deployment = TASK / "delivery/edge-g2-actual-action/manifest.json"
    paper = read(deployment)
    strong = AUX / "official-closeout.json"
    matched = read(strong)["groups"]["aux"]["weight_sha256"]
    models = {}
    for arm in MOTION_ARMS:
        if arm == "six-components":
            weight = AUX / "trained/six-components/weights.pt"
            expected = matched
        else:
            weight = checkpoint(HEAD_SEED, arm)
            expected = selection["weights"][f"{arm}-{HEAD_SEED}"]
        evidence = weight.with_name("complete.json")
        if read(evidence)["weights_sha256"] != expected or sha(weight) != expected:
            raise ValueError(f"Unproven model identity {arm}")
        models[arm] = {"path": str(weight), "sha256": expected, "receipt": bind(evidence)}
    if (models["native-soft-mix"]["sha256"] != paper["checkpoint_sha256"] or
            models["original"]["sha256"] != paper["source_generator"]):
        raise ValueError("Paper deployment does not bind to the requested heads")
    observations = read(RUNTIME / "manifest.json")
    complete = list(observations["observations"])
    padded = observations["availability"]["padded_targets"]
    scarce = next(key for key in complete if key not in padded)
    smoke = [scarce, *padded]
    revision = (TEAM / "runtime/waymo-revision").read_text().strip()
    scorer = TEAM / f"runtime/waymo-open-dataset-{revision}/src/waymo_open_dataset"
    sources = [*sorted(HERE.glob("*.py")), HERE / "run.sh", REVIEW, original, deployment, strong,
               TASK / "src/edge_proposals/model.py", TASK / "src/edge_full_support/calibrate.py",
               TASK / "src/edge_backbone/sft.py", TASK / "src/edge_backbone/model.py",
               TASK / "src/edge_backbone/sft_contract.py", TEAM / "infer.py", TEAM / "prepare.py",
               OPTICS / "native_lens.py", OPTICS / "native-profile.json", TEAM / "score.py",
               TEAM / "runtime/waymo-revision", scorer / "metrics/python/rater_feedback_utils.py",
               RUNTIME / "manifest.json", RUNTIME / "labels.json"]
    config = {"status": "FROZEN_WOD_E2E_PUBLIC_VALIDATION_ADAPTED_G2",
              "seeds": {"head": HEAD_SEED, "expert": SEED}, "heads": models,
              "backbone": sft_identity(verify_weights=True), "targets": complete, "padding_targets": padded,
              "smoke": smoke, "sources": [bind(path) for path in sources]}
    heads(config)
    once(FREEZE, config)
    print(f"Frozen {len(complete)} labeled frames, {len(smoke)} DSW anchors", flush=True)


class WaymoInputs:
    def __init__(self, edge):
        sys.path.append(str(TEAM))
        from infer import HEIGHT, WIDTH, load_target_rig, native_lens, optics, positions, read_rgb
        from navsim_data import COMMANDS, resample

        load_target_rig()
        self.width, self.height = WIDTH, HEIGHT
        self.optics, self.native_lens, self.read_rgb, self.positions = optics, native_lens, read_rgb, positions
        self.commands, self.resample, self.edge = COMMANDS, resample, edge

    def prepare(self, key, row):
        source = row["input"]["path"]
        if sha(source) != row["input"]["sha256"]:
            raise ValueError(f"Changed observations for {key}")
        directory = Path(source).parent
        data = read(source)
        history = data["history"]
        times = np.array([r["t_us"] - data["t0_us"] for r in history], np.int64)
        if list(times) != row["nominal_capture_offsets_us"] or np.any(np.diff(times) <= 0) or times[-1] != 0:
            raise ValueError(f"Invalid capture clock for {key}")
        physical = sorted(data["calibration"])
        parameters = tuple(self.optics(data["calibration"][name]) for name in physical)
        frames, indices, stamps = [], [], []
        decoded = {}
        for index, camera in CAMERAS.items():
            x, y, owning = self.native_lens.native_maps(self.height, self.width, parameters, camera)
            for desired in (FRONT if index in (1, 6) else SIDE):
                selected = max(0, bisect_right(times, desired) - 1)
                actual = int(times[selected])
                if actual != desired and desired not in row["missing_nominal_offsets_us"]:
                    raise ValueError(f"Unregistered image fill {key}/{camera}/{desired}")
                rgb = np.empty((self.height, self.width, 3), dtype=np.uint8)
                for owner in np.unique(owning):
                    name = physical[owner]
                    cal = data["calibration"][name]
                    image = directory / history[selected]["images"][name]
                    if image not in decoded:
                        decoded[image] = self.read_rgb(image, cal["width"], cal["height"])
                    mask = owning == owner
                    cols = np.flatnonzero(mask.any(axis=0))
                    span = slice(cols[0], cols[-1] + 1)
                    warped = cv2.remap(decoded[image], x[:, span], y[:, span], cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REPLICATE)
                    np.copyto(rgb[:, span], warped, where=mask[:, span, None])
                frames.append(rgb)
                indices.append(index)
                stamps.append(actual)
        if len(frames) != 22 or max(stamps) != 0:
            raise ValueError(f"Invalid observation layout {key}")
        past = self.positions(data["ego"], data["t0_us"])
        poses = np.array([(p.pose.vec.x, p.pose.vec.y, 2 * np.arctan2(p.pose.quat.z, p.pose.quat.w)) for p in past])
        if not np.allclose(poses[-1], 0):
            raise ValueError(f"Nonzero current rear axle origin {key}")
        clock = np.array([p.timestamp_us for p in past]) - data["t0_us"]
        if clock[0] > -1_900_000 or clock[-1] != 0:
            raise ValueError(f"Insufficient native ego poses for {key}")
        xyz, rot = self.resample(clock, poses, np.arange(-1_900_000, 1, 100_000))
        ticks = np.searchsorted(clock, np.arange(-1_500_000, 1, 500_000))
        command = COMMAND[data["ego"]["intent"]]
        onehot = np.eye(4, dtype=np.float32)[command]
        aux = torch.tensor(np.concatenate((poses[ticks].ravel(), onehot, row["dynamic"], onehot)),
                           dtype=torch.float32)[None]
        if aux.shape != (1, 24) or not torch.isfinite(aux).all():
            raise ValueError(f"Invalid auxiliary conditioning for {key}")
        sample = {"image_frames": torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)[:, None],
                  "camera_indices": torch.tensor(indices), "absolute_timestamps": torch.tensor(stamps),
                  "camera_pixel_bounds": self.edge.bounds, "ego_history_xyz": xyz, "ego_history_rot": rot,
                  "nav_text": [self.commands[command]]}
        return self.edge.prepare_sample(sample, 0), aux


@torch.inference_mode()
def predict(key, row, inputs, edge, models, check):
    started = perf_counter()
    packed, aux = inputs.prepare(key, row)
    data, cameras, offsets = packed
    expert_data = {**data, "tokenized_data": dict(data["tokenized_data"])}
    features = edge.forward(packed, check_causal=check)
    context = [torch.from_numpy(features[k]).view(torch.bfloat16)[None] for k in ("z", "query")]
    poses = None
    predictions = {}
    slots = {}
    for arm, model in models.items():
        candidates, logits = model(*context, aux)
        if (candidates.shape != (1, 64, 8, 3) or logits.shape != (1, 64, 2) or
                not torch.isfinite(candidates).all() or not torch.isfinite(logits).all()):
            raise ValueError(f"Invalid proposals for {arm}/{key}")
        if poses is not None and not torch.equal(poses, candidates):
            raise ValueError(f"Motion support differs for {arm}/{key}")
        poses = candidates
        index = int(logits.sigmoid().mean(-1).argmax(1).item())
        slots[arm] = index
        predictions[arm] = candidates[0, index].tolist()
    torch.manual_seed(SEED)
    expert_data = edge.driver._helper.to_device(expert_data, edge.device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        xyz, rotations, _ = edge.model.sample_trajectories_from_data(
            data=expert_data, num_traj_sets=1, num_traj_samples=1)
    if (xyz.shape != (1, 1, 1, 64, 3) or rotations.shape != (1, 1, 1, 64, 3, 3) or
            not torch.isfinite(xyz).all() or not torch.isfinite(rotations).all()):
        raise ValueError(f"Invalid single native G2 trajectory for {key}")
    predictions["expert"] = xyz[0, 0, 0].float().cpu().tolist()
    return {"frame_name": key, "selected_slots": slots, "trajectories": predictions,
            "shared_candidates_sha256": digest(poses), "camera_indices": cameras.tolist(),
            "capture_offsets_us": offsets.tolist(), "aux": aux[0].tolist(),
            "feature_sha256": {k: digest(features[k]) for k in ("z", "query")},
            "input_sha256": row["input"]["sha256"], "seconds": perf_counter() - started}


def worker(profile, rank, world):
    from sft import SFTFeatures

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).name != "PPU-ZW810E":
        raise RuntimeError("Each worker requires a single assigned PPU-ZW810E")
    config = read(FREEZE)
    if rank == 0:
        for item in config["sources"]:
            # Only the scoring process accesses the labeled reference file.
            if item["path"] != str(RUNTIME / "labels.json") and sha(item["path"]) != item["sha256"]:
                raise ValueError(f"Frozen source changed: {item['path']}")
    observations = read(RUNTIME / "manifest.json")["observations"]
    target = OUT / profile
    ids = (config["smoke"] if profile == "dsw" else config["targets"])[rank::world]
    if not ids or (world != 1 if profile == "dsw" else world != 16):
        raise ValueError("Unexpected DSW/DLC worker topology")
    devices = torch.cuda.get_device_properties(0)
    hardware = {"rank": rank, "name": devices.name, "uuid": str(devices.uuid),
                "visible": os.getenv("CUDA_VISIBLE_DEVICES"), "torch": str(torch.__version__)}
    print(hardware, flush=True)
    folder = target / "frames"
    identity = sha(FREEZE)
    todo = []
    for key in ids:
        path = folder / f"{key}.json"
        if path.exists():
            previous = read(path)
            if (previous["frame_name"] != key or previous["freeze_sha256"] != identity or
                    sorted(previous["trajectories"]) != sorted(ARMS) or previous["worker"] == {}):
                raise ValueError(f"Unreusable worker frame {path}")
        else:
            todo.append(key)
    if todo:
        models = heads(config)
        edge = SFTFeatures()
        inputs = WaymoInputs(edge)
        for key in todo:
            result = predict(key, observations[key], inputs, edge, models, check=profile == "dsw")
            once(folder / f"{key}.json", {**result, "freeze_sha256": identity, "worker": hardware})
            print(f"{key} {result['seconds']:.3f}s {result['selected_slots']}", flush=True)
    for key in ids:
        if read(folder / f"{key}.json")["worker"]["rank"] != rank:
            raise ValueError("Worker rank assignment changed for a persisted frame")
    once(target / f"rank-{rank:02d}.json", {"worker": hardware, "frames": ids, "freeze_sha256": identity})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "worker"))
    parser.add_argument("--profile", choices=("dsw", "dlc"), default="dsw")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze()
    else:
        worker(args.profile, args.rank, args.world)
