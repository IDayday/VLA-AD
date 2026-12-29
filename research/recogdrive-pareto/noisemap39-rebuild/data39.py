"""Official-split image observations with per-scene, multi-solution SFT targets.

Reads existing observation packs and completed native-control chunks. No frozen
VLM features or learned trajectory scores enter this training data path.
"""
from functools import lru_cache
import json
import os
from pathlib import Path
import pickle

import numpy as np
import torch

from alpamayo2edge_sft.processor import (Alpamayo2EdgeCollator,
                                         get_preprocess_data_fn_from_model_config)
from intent39 import AUTO, REQUESTS
from navsim_data import observation


@lru_cache(maxsize=4)
def controls(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def relocate(path):
    legacy = os.environ.get("R39_LEGACY_DATA_ROOT", "").rstrip("/")
    if legacy and path.startswith(legacy + "/") and os.environ.get("R39_DATA_ROOT"):
        return os.environ["R39_DATA_ROOT"].rstrip("/") + path[len(legacy):]
    return path


@lru_cache(maxsize=16)
def load(path):
    with Path(relocate(path)).open("rb") as stream:
        return pickle.load(stream)


def requests(topology, longitudinal):
    top = int(topology) if topology >= 0 else 5
    speed = np.flatnonzero(longitudinal == 1).tolist()
    return [top * 5 + int(value) for value in speed] if speed else [top * 5 + 4]


def rl_supervision(out, number, seed, epoch):
    """Private training-only witnesses/teachers; no images or policy inputs."""
    data = controls(str(Path(out) / "private/controls" / f"part-{number // 128:04d}.npz"))
    positions = np.flatnonzero(data["row"] == number)
    valid = (data["score"][positions][:, [1, 2, 4, 5, 6]] >= 1 - 1e-7).all(1)
    by_request, choices = {}, {}
    for position, good in zip(positions, valid):
        if not good:
            continue
        choices[int(position)] = requests(data["topology"][position], data["longitudinal"][position])
        for intent in choices[int(position)]:
            by_request.setdefault(intent, []).append(int(position))
    witnesses = np.zeros(REQUESTS, bool)
    witnesses[list(by_request)] = True
    if not by_request:
        return witnesses, []
    rng = np.random.default_rng([seed, epoch, number, 390501])
    gt = [position for position in choices if data["group"][position] == -1]
    intent = int(rng.choice(choices[gt[0]])) if gt else int(rng.choice(list(by_request)))
    first = gt[0] if gt else int(rng.choice(by_request[intent]))
    alternative = [value for value in by_request if value != intent] or list(by_request)
    other_intent = int(rng.choice(alternative))
    candidates = [position for position in by_request[other_intent] if data["group"][position] >= 0]
    second = int(rng.choice(candidates or by_request[other_intent]))
    return witnesses, [(torch.from_numpy(data["action"][position].copy()), torch.tensor(request), 1.)
                        for position, request in [(first, intent), (second, other_intent)]]


class RebuiltDataset(torch.utils.data.Dataset):
    def __init__(self, out, split, observation_packs, model_config, camera_pixel_bounds, seed=901931, global_batch=128):
        self.out = Path(out)
        self.split = split
        self.rows = json.loads((self.out / "private/rosters" / (split + ".json")).read_text())
        self.packs = Path(observation_packs)
        self.bounds = {int(key): tuple(value) for key, value in camera_pixel_bounds.items()}
        self.seed = seed
        self.global_batch = global_batch
        self.epoch = 0
        self.preprocess = get_preprocess_data_fn_from_model_config(
            model_config=model_config,
            components_order=["image", "traj_history", "nav_instruction", "prompt", "traj_future"],
            components_prompt=["traj_future"], label_components=["traj_future"], generation_mode=False)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        n = 2 * len(self.rows)
        return (n + self.global_batch - 1) // self.global_batch * self.global_batch

    def observation(self, row, history_xyz, history_rot):
        current = row["frame_index"]
        log = Path(row["raw_path"]).stem
        try:
            root, frames, histories = load(str(self.packs / (log + ".inputs.pkl")))
        except FileNotFoundError:
            root, frames, histories = row["sensor_root"], {}, {}
        if current in histories:
            views = [frames[k] for k in range(current - 3, current + 1)]
            command = int(histories[current][1])
        else:
            raw = load(row["raw_path"])
            fields = ("cam_intrinsic", "sensor2lidar_rotation", "distortion")
            cameras = ("CAM_L0", "CAM_F0", "CAM_R0", "CAM_L2", "CAM_R2", "CAM_L1", "CAM_R1")
            views = [{camera: (frame["cams"][camera]["data_path"],
                               tuple(np.concatenate([np.asarray(frame["cams"][camera][field]).ravel()
                                                     for field in fields]))) for camera in cameras}
                     for frame in raw[current - 3:current + 1]]
            command = int(np.argmax(raw[current]["driving_command"]))
            root = row["sensor_root"]
        sensor = os.environ.get("R39_TEST_SENSOR_ROOT") if self.split == "test" else os.environ.get("R39_SENSOR_ROOT")
        if sensor:
            prefix = os.environ.get("R39_LEGACY_TEST_SENSOR_ROOT" if self.split == "test" else
                                    "R39_LEGACY_SENSOR_ROOT", "").rstrip("/")
            root = sensor.rstrip("/") + root[len(prefix):] if prefix and root.startswith(prefix) else relocate(root)
        else:
            root = relocate(root)
        yaw = np.arctan2(history_rot[:, 1, 0], history_rot[:, 0, 0])
        history_four = np.column_stack((history_xyz[[4, 9, 14, 19], :2], yaw[[4, 9, 14, 19]]))
        sample = observation(root, views, history_four, command, False, self.bounds)
        sample["ego_history_xyz"] = torch.from_numpy(history_xyz.copy())[None]
        sample["ego_history_rot"] = torch.from_numpy(history_rot.copy())[None]
        return sample

    def __getitem__(self, index):
        actual = 2 * len(self.rows)
        padded = index >= actual
        tail = actual % self.global_batch
        last_batch = tail and index >= actual - tail
        exposure_weight = 0. if padded else self.global_batch / tail if last_batch else 1.
        if padded:
            index = 0
        row = self.rows[index // 2]
        number, slot = int(row["row"]), index % 2
        data = controls(str(self.out / "private/controls" / f"part-{number // 128:04d}.npz"))
        positions = np.flatnonzero(data["row"] == number)
        metric = data["score"][positions]
        qualified = (metric[:, [1, 2, 4, 5, 6]] >= 1 - 1e-7).all(1)
        by_request = {}
        choices = {}
        for position, good in zip(positions, qualified):
            choices[int(position)] = requests(data["topology"][position], data["longitudinal"][position])
            if good:
                for request in choices[int(position)]:
                    by_request.setdefault(request, []).append(int(position))
        target = np.zeros(REQUESTS, np.float32)
        known = [request for request in by_request if request != AUTO]
        if known:
            target[known] = 1 / len(known)
        rng = np.random.default_rng([self.seed, self.epoch, number, slot])
        gt = positions[data["group"][positions] == -1]
        usable_gt = [int(position) for position in gt if qualified[np.flatnonzero(positions == position)[0]]]
        sample_weight = 1.
        if slot == 0 and usable_gt:
            chosen = usable_gt[0]
            request = int(rng.choice(choices[chosen]))
        elif by_request:
            request = int(rng.choice(list(by_request)))
            candidates = [p for p in by_request[request] if data["group"][p] >= 0]
            chosen = int(rng.choice(candidates or by_request[request]))
        else:
            # Keep the scene in the roster; no physically rejected trajectory
            # becomes a positive SFT target. All such scenes remain usable in RL.
            chosen, request, sample_weight = int(positions[0]), AUTO, 0.
        sample = self.observation(row, data["history_xyz"][chosen], data["history_rot"][chosen])
        sample["ego_future_xyz"] = torch.from_numpy(data["future_xyz"][chosen].copy())[None]
        sample["ego_future_rot"] = torch.from_numpy(data["future_rot"][chosen].copy())[None]
        return dict(clip_id=str(number), t0_us=0, requested_t0_us=0,
                    tokenized_data=self.preprocess(data=sample),
                    **{key: value for key, value in sample.items() if key.startswith("ego_")},
                    r39_action=torch.from_numpy(data["action"][chosen].copy()),
                    intent_ids=torch.tensor(request), router_target=torch.from_numpy(target),
                    sample_weight=torch.tensor(sample_weight * exposure_weight))


class RebuiltCollator(Alpamayo2EdgeCollator):
    def __call__(self, samples):
        result = super().__call__(samples)
        for name in ("r39_action", "intent_ids", "router_target"):
            result["traj_data"][name] = torch.stack([sample[name] for sample in samples])
        result["sample_weight"] = torch.stack([sample["sample_weight"] for sample in samples])
        return result


class ObservationDataset(RebuiltDataset):
    """Generation observations only: no candidate/intent/score/target is returned."""
    def __init__(self, *args, model_config, **kwargs):
        super().__init__(*args, model_config=model_config, **kwargs)
        self.preprocess = get_preprocess_data_fn_from_model_config(
            model_config=model_config,
            components_order=["image", "traj_history", "nav_instruction", "prompt", "traj_future"],
            components_prompt=["traj_future"], label_components=["traj_future"], generation_mode=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        number = int(row["row"])
        data = controls(str(self.out / "private/controls" / f"part-{number // 128:04d}.npz"))
        position = int(np.flatnonzero((data["row"] == number) & (data["group"] == -1))[0])
        sample = self.observation(row, data["history_xyz"][position], data["history_rot"][position])
        return dict(clip_id=str(number), t0_us=0, requested_t0_us=0,
                    tokenized_data=self.preprocess(data=sample),
                    ego_history_xyz=sample["ego_history_xyz"], ego_history_rot=sample["ego_history_rot"])


class TestObservationDataset(ObservationDataset):
    """Final NavTest inputs from the observed past only, without target caches."""
    def __getitem__(self, index):
        from controls39 import rotations
        row = self.rows[index]
        current = row["frame_index"]
        raw = load(row["raw_path"])
        poses = []
        for frame in raw[current - 3:current + 1]:
            q = np.asarray(frame["ego2global_rotation"], dtype=float)
            w, x, y, z = q / np.linalg.norm(q)
            yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            poses.append([*frame["ego2global_translation"][:2], yaw])
        poses = np.asarray(poses)
        origin = poses[-1].copy()
        c, s = np.cos(origin[2]), np.sin(origin[2])
        poses[:, :2] = (poses[:, :2] - origin[:2]) @ np.array([[c, -s], [s, c]])
        poses[:, 2] = np.unwrap(poses[:, 2] - origin[2])
        times, sample_times = np.arange(-3, 1) * .5, np.arange(-19, 1) * .1
        xyz = np.zeros((20, 3), np.float32)
        xyz[:, :2] = np.column_stack([np.interp(sample_times, times, poses[:, j]) for j in range(2)])
        rot = rotations(np.interp(sample_times, times, poses[:, 2]))
        sample = self.observation(row, xyz, rot)
        return dict(clip_id=str(row["row"]), t0_us=0, requested_t0_us=0,
                    tokenized_data=self.preprocess(data=sample),
                    ego_history_xyz=sample["ego_history_xyz"], ego_history_rot=sample["ego_history_rot"])
