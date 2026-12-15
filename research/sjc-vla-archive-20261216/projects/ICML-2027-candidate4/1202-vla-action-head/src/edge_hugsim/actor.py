"""Run the native G2 expert or a frozen single-action head inside HUGSIM."""

import argparse
import hashlib
import importlib.util
import json
from multiprocessing.connection import Connection
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

import numpy as np
import torch

from contract import EARLY, EDGE, FROZEN, STUDENTS, read, sha


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().contiguous()
        shape = str(tuple(value.shape))
        dtype = str(value.dtype)
        data = value.reshape(-1).view(torch.uint8).numpy().tobytes()
    else:
        value = np.ascontiguousarray(value)
        shape, dtype, data = str(value.shape), str(value.dtype), value.tobytes()
    return hashlib.sha256((shape + dtype).encode() + data).hexdigest()


class CapturingProcessor:
    def __init__(self, processor):
        self.processor = processor
        self.sample = None

    def preprocess(self, sample, **options):
        self.sample = sample
        return self.processor.preprocess(sample, **options)


class LiveG2:
    def __init__(self, entry, engineering):
        sys.path[:0] = [str(EDGE), str(FROZEN)]
        from sft import SFTFeatures
        from hg_observations import ObservationHistory
        from features_online import prompt_and_aux

        self.edge = SFTFeatures()
        native = import_file("registered_hugsim_actor", EARLY / "hugsim_actor.py")
        self.history = object.__new__(native.ClosedLoopAgent)
        self.history.processor = CapturingProcessor(self.edge.agent.processor)
        self.auxiliary_class = ObservationHistory
        self.auxiliary = prompt_and_aux
        self.device = torch.device("cuda:0")
        self.entry, self.engineering = entry, engineering
        self.head, self.bank, self.student = None, None, None
        if entry["kind"] == "custom":
            if sha(entry["plugin"]) != entry["plugin_sha256"] or sha(entry["weights"]) != entry["weights_sha256"]:
                raise ValueError("Frozen custom actor source or weights changed")
            extension = import_file("frozen_custom_edge_head", entry["plugin"])
            self.head = extension.load_policy(Path(entry["weights"]), device=self.device)
        elif entry["kind"] in ("direct", "static"):
            self.student = import_file("edge_student_live_model", STUDENTS / "model.py")
            if sha(entry["weights"]) != entry["weights_sha256"]:
                raise ValueError("Frozen head weights changed")
            self.head = self.student.make_head(entry["method"]).eval()
            self.head.load_state_dict(torch.load(entry["weights"], map_location="cpu", weights_only=True))
            if entry["kind"] == "static":
                bank = Path(__file__).resolve().parents[2] / "results/drivesuprim-pack/vocab_10hz.npy"
                expected = "cc44a31e75a53406db59f026f0358de97931e726f10254542f98d2a87a38ad35"
                if sha(bank) != expected:
                    raise ValueError("Static HUGSIM candidate bank differs from training")
                self.bank = np.ascontiguousarray(np.load(bank, allow_pickle=False)[:, 4::5], dtype=np.float32)

    def begin(self, scenario):
        self.history.reset()
        self.aux_history = self.auxiliary_class(scenario)

    @torch.inference_mode()
    def forward(self, step, rgb, info, seed):
        native = self.history.item((step, rgb, info))
        sample = {**self.history.processor.sample, **{k: native[k] for k in ("ego_history_xyz", "ego_history_rot")}}
        batch = self.edge.agent.collator([native])
        packed = {"tokenized_data": batch["tokenized_data"], **batch["traj_data"]}
        camera_order = self.edge.canonical_frame_order(sample["camera_indices"], sample["absolute_timestamps"])
        cameras = sample["camera_indices"][camera_order].numpy().astype(np.uint8)
        offsets = sample["absolute_timestamps"][camera_order].numpy().astype(np.int32)
        if len(cameras) != 22 or np.any(offsets > 0) or max(offsets) != 0:
            raise ValueError("Expected 22 causal HUGSIM camera frames, including the present")
        if self.engineering:
            expected, expected_cameras, expected_offsets = self.edge.prepare_sample(sample, 0)
            if not np.array_equal(cameras, expected_cameras) or not np.array_equal(offsets, expected_offsets):
                raise ValueError("Live and registered camera ordering differ")
            if (set(expected["tokenized_data"]) != set(packed["tokenized_data"])
                    or any(not torch.equal(packed["tokenized_data"][key], value)
                           for key, value in expected["tokenized_data"].items())
                    or any(not torch.equal(packed[key], expected[key]) for key in ("ego_history_xyz", "ego_history_rot"))):
                raise ValueError("Frozen G2 feature and expert prompt inputs differ")
        _, aux = self.auxiliary(self.aux_history.payload({"rgb": rgb}, info, step)["case"])
        if aux.shape != (24,) or not np.isfinite(aux).all():
            raise ValueError("Expected 24-dimensional causal ego auxiliary state")
        audit = {"camera_ids": cameras.tolist(), "camera_capture_offsets_us": offsets.tolist(),
                 "timestamp_us": native["t0_us"], "command": sample["nav_text"][0],
                 "aux": aux.tolist(), "aux_sha256": digest(aux)}
        if step == 0 or self.engineering:
            audit.update({"rgb_sha256": {key: digest(value) for key, value in sorted(rgb.items())},
                          "capture_pixels_sha256": [digest(sample["image_frames"][i]) for i in camera_order],
                          "ego_history_sha256": {key: digest(packed[key]) for key in ("ego_history_xyz", "ego_history_rot")},
                          "tokenized_sha256": {key: digest(value) for key, value in packed["tokenized_data"].items()}})
        kind = self.entry["kind"]
        torch.manual_seed(seed)
        features = None
        if kind != "expert" or self.engineering:
            # The transformer forward can replace token tensors inside its own input dictionary.
            feature_input = {**packed, "tokenized_data": dict(packed["tokenized_data"])}
            features = self.edge.forward((feature_input, cameras, offsets),
                                         check_causal=self.engineering and step == 0)
            audit.update({"spatial_shape": list(features["z"].shape), "query_shape": list(features["query"].shape),
                          "feature_dtype": "bfloat16"})
            if step == 0:
                audit["first_features_sha256"] = {key: digest(features[key]) for key in ("z", "query")}
        choice = None
        if kind == "expert":
            expert_input = {"tokenized_data": {key: value.to(self.device) for key, value in packed["tokenized_data"].items()},
                            **{key: packed[key].to(self.device) for key in ("ego_history_xyz", "ego_history_rot")}}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                xyz, rotation, _ = self.edge.model.sample_trajectories_from_data(
                    data=expert_input, num_traj_sets=1, num_traj_samples=1)
            if xyz.shape != (1, 1, 1, 64, 3):
                raise ValueError("Expected a single native G2 trajectory")
            xy = xyz[0, 0, 0, 4:40:5, :2].float()
            angles = rotation[0, 0, 0, 4:40:5].float()
            plan = torch.column_stack((xy, torch.atan2(angles[:, 1, 0], angles[:, 0, 0])))
        else:
            z, query = (torch.from_numpy(features[key]).view(torch.bfloat16)[None]
                        for key in ("z", "query"))
            state = torch.from_numpy(aux)[None]
            if kind == "custom":
                plan = self.head(z.to(self.device), query.to(self.device), state.to(self.device))[0]
            else:
                # B/C and benchmark inference fix the head projection and controls in FP32.
                plans, choice = self.student.predict(self.entry["method"], self.head, z, query, state, self.bank)
                plan = plans[0]
        poses = plan.float().cpu().numpy()
        if poses.shape != (8, 3) or not np.isfinite(poses).all():
            raise ValueError("Expected a finite eight-pose forward/left trajectory")
        controls = np.column_stack((-poses[:, 1], poses[:, 0]))
        audit.update({"head_template_id": int(choice[0]) if choice is not None else None,
                      "native_plan": poses.tolist(), "control_waypoints": controls.tolist()})
        return controls, audit


def serve(pipe, entry, engineering):
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1:
        raise ValueError("Exactly one physical PPU must be assigned per HUGSIM actor")
    gpu = torch.cuda.get_device_properties(0)
    if gpu.name != "PPU-ZW810E":
        raise ValueError(f"Unexpected HUGSIM hardware: {gpu.name}")
    policy = LiveG2(entry, engineering)
    pipe.send({"status": "READY", "uuid": str(gpu.uuid), "device": gpu.name,
               "visible": os.getenv("CUDA_VISIBLE_DEVICES", ""), "torch": str(torch.__version__)})
    session = None
    while True:
        command, *arguments = pipe.recv()
        if command == "QUIT":
            return
        if command == "BEGIN":
            session, scenario = arguments
            policy.begin(scenario)
            step = 0
            pipe.send({"status": "BEGIN", "session_seed": session})
            continue
        if command != "STEP" or session is None:
            raise ValueError(f"Unknown HUGSIM actor request {command}")
        begun = perf_counter()
        rgb, info = arguments
        seed = session + step
        control, trace = policy.forward(step, rgb, info, seed)
        pipe.send({"status": "STEP", "plan": control, "choice": 0, "candidate_count": 1,
                   "forced_candidates": [], "inference_seed": seed, "trace": trace,
                   "milliseconds": 1000 * (perf_counter() - begun)})
        step += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd", type=int, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    args = parser.parse_args()
    run = read(args.protocol)
    with Connection(args.fd) as pipe:
        try:
            serve(pipe, run["models"][args.arm], run["engineering"])
        except EOFError:
            pass
        except BaseException:
            pipe.send({"status": "FAILED", "error": traceback.format_exc()})
            raise
