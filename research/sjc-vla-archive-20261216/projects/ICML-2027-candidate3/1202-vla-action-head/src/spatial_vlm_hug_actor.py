"""Frozen spatial ensemble and strict previous-plan policy on causal HUGSIM observations."""

import argparse
from collections import deque
import hashlib
import math
from multiprocessing.connection import Connection
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback
from unittest.mock import patch

import numpy as np

from zero_hug_protocol import FROZEN, NOISES, TASK, action_seed, read


POLICIES = ("tracked", "tracked-strict-history")
BETA = .005
HALF_SECOND = 2
WINDOW = 7
FIELDS = {"ego_box", "timestamp", "ego_velo", "accelerate", "ego_steer", "command", "calibration"}


def signature(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def frame(info, commands):
    x, y, yaw = (*info["ego_box"][:2], info["ego_box"][-1])
    speed = float(info["ego_velo"])
    yaw_rate = -speed * math.tan(float(info["ego_steer"])) / 2.7
    return {
        "ego2global_translation": [float(x), float(y), 0.],
        "ego2global_rotation": [math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)],
        "ego_dynamic_state": [speed, 0., float(info["accelerate"]), speed * yaw_rate],
        "driving_command": np.eye(4)[commands[int(info["command"])]].tolist(),
    }


class FourFrames:
    def __init__(self, scenario):
        self.scenario = scenario
        self.frames = deque(maxlen=WINDOW)

    def update(self, info, step):
        from credit_inertia import observation
        from hg_observations import COMMANDS

        timestamp = round(float(info["timestamp"]) * 1_000_000)
        if self.frames and self.frames[-1]["timestamp"] + 250_000 != timestamp:
            raise ValueError("HUGSIM measurements departed from the released quarter-second clock")
        now = frame(info, COMMANDS)
        now.update(timestamp=timestamp, log_name=self.scenario, token=f"{self.scenario}/{step}")
        self.frames.append(now)
        active = list(self.frames)
        current = [active[-1-i*HALF_SECOND] if len(active) > i*HALF_SECOND else None for i in (3, 2, 1, 0)]
        eligible = all(item is not None for item in current)
        for index, item in enumerate(current):
            if item is not None:
                continue
            first = active[0]
            heading = 2 * math.atan2(first["ego2global_rotation"][3], first["ego2global_rotation"][0])
            missing_time = (timestamp - (3-index) * 500_000 - first["timestamp"]) * 1e-6
            x, y, z = first["ego2global_translation"]
            d = missing_time * first["ego_dynamic_state"][0]
            current[index] = {**first, "ego2global_translation":
                              [x+d*math.cos(heading), y+d*math.sin(heading), z]}
        ticks = [observation(item, self.scenario) for item in current] if eligible else []
        return current, ticks


class Encoder:
    """Take the native language prefix and spatial grid from one InternViT pass."""

    def __init__(self, device):
        from vlm_prefix import ReCogDrivePrefix

        self.prefix = ReCogDrivePrefix(device)
        if self.prefix.model.select_layer != -1:
            raise ValueError("The frozen spatial head needs the native final InternViT layer")

    def encode(self, image, states, prior=None, check=False):
        import torch
        from torch.nn import functional as F
        from spatial_vlm import CHANNELS, GRID
        from vlm_prefix import load_pixels

        model = self.prefix.model
        if prior is not None:
            pixels, layout, embedding, grid, calibration = prior
            with patch("vlm_prefix.load_pixels", return_value=(pixels, layout)), patch.object(
                    model, "extract_feature", return_value=embedding):
                observed = self.prefix.encode(image, states)
            return observed, grid, None

        pixels, layout = load_pixels(image)
        hidden = []
        handle = model.vision_model.register_forward_hook(
            lambda _module, _inputs, result: hidden.append(result.last_hidden_state))
        native = model.extract_feature
        embedding = []

        def capture(values):
            features = native(values)
            embedding.append(features)
            return features

        try:
            with patch("vlm_prefix.load_pixels", return_value=(pixels, layout)), patch.object(
                    model, "extract_feature", side_effect=capture):
                observed = self.prefix.encode(image, states)
        finally:
            handle.remove()
        rows, cols = layout
        if len(embedding) != 1 or len(hidden) != 1 or rows*cols <= 1 or hidden[0].shape != (
                rows*cols+1, 1025, CHANNELS):
            raise ValueError("Unexpected native InternViT grid geometry")
        tiled = hidden[0][:-1, 1:].reshape(rows, cols, 32, 32, CHANNELS)
        lattice = tiled.permute(4, 0, 2, 1, 3).reshape(1, CHANNELS, rows*32, cols*32)
        grid = F.adaptive_avg_pool2d(lattice.float(), GRID)[0].permute(1, 2, 0).half().contiguous()
        if check:
            reference = self.prefix.encode(image, states)
            np.testing.assert_array_equal(reference["prefix"], observed["prefix"])
            np.testing.assert_array_equal(reference["aux"], observed["aux"])
            with torch.inference_mode():
                reference_hidden = model.vision_model(
                    pixel_values=pixels.to(self.prefix.device, torch.bfloat16),
                    output_hidden_states=False, return_dict=True).last_hidden_state
            torch.testing.assert_close(hidden[0], reference_hidden, atol=0, rtol=0)
        return observed, grid, (pixels, layout, embedding[0])


class ActorPolicy:
    def __init__(self, plan, runtime):
        from vlm_prefix import configure_runtime

        configure_runtime(runtime / "vlm")
        for name in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR"):
            path = runtime / name.lower()
            path.mkdir(parents=True, exist_ok=True)
            os.environ[name] = str(path)
        os.environ["TORCH_COMPILE_DISABLE"] = "1"
        sys.path[:0] = [str(TASK / "cache/vlm-deps"), str(FROZEN)]
        import torch
        from credit_inertia import Tracker
        from spatial_vlm_formal import FrozenSpatialPolicy

        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.device = torch.device("cuda:0")
        self.encoder = Encoder(str(self.device))
        self.policy = FrozenSpatialPolicy(plan["model"], self.device)
        self.tracker = self._tracker(runtime, Tracker)
        np.testing.assert_array_equal(self.tracker.vocabulary, self.policy.commands.cpu().numpy())
        self.mechanical = plan["scope"] != "full"

    @staticmethod
    def _tracker(runtime, tracker):
        # Tracker reads its fixed v2.2 assets and uses process-private cache paths.
        import credit_inertia
        credit_inertia.CACHE = runtime / "navsim"
        return tracker()

    def begin(self, scenario, noise, policy):
        if noise not in NOISES or policy not in POLICIES:
            raise ValueError("Unexpected spatial closed-loop arm")
        self.scenario, self.noise, self.arm = scenario, noise, policy
        self.history = FourFrames(scenario)
        self.visual = deque(maxlen=HALF_SECOND)
        self.step_index = 0

    def menu(self, observed, grid, calibration, check):
        import torch
        from policy_credit_features import encode
        from spatial_vlm_head import SpatialFrame

        spatial = SpatialFrame(torch.as_tensor(observed["prefix"], device=self.device)[None], grid[None],
                               torch.as_tensor(calibration, device=self.device)[None])
        aux = torch.as_tensor(observed["aux"], device=self.device)[None]
        ids, values, _, chosen = encode(self.policy, spatial, aux)
        if check:
            original, menu = self.policy.decide(spatial, aux)
            torch.testing.assert_close(original, chosen, atol=0, rtol=0)
            torch.testing.assert_close(menu, ids, atol=0, rtol=0)
        return ids[0].cpu().numpy(), values[0].cpu().numpy(), int(chosen[0])

    def previous(self, frames, ticks):
        from credit_inertia import shift
        from credit_inertia_history import history_from_three

        source, image, features = self.visual[0]
        if source != self.step_index-HALF_SECOND or not shift(ticks[-3], ticks[-2]) or shift(*ticks[-2:]) != 5:
            raise ValueError("The reconstructed history left the current four-tick observation")
        observed, grid, _ = self.encoder.encode(image, history_from_three(frames[:3]), prior=features)
        return self.menu(observed, grid, features[-1], False)[-1]

    def step(self, image, info, step):
        from credit_inertia import choose
        from credit_inertia_ec import strict_mask
        from zero_hug_actor import to_hugsim

        if step != self.step_index or set(info) != FIELDS:
            raise ValueError("Spatial actor received a non-causal or undeclared input")
        start = perf_counter()
        calibration = np.asarray(info["calibration"], dtype=np.float32)
        frames, ticks = self.history.update(info, step)
        check = self.mechanical and step == 0 and self.arm == POLICIES[0]
        observed, grid, features = self.encoder.encode(image, frames, check=check)
        encoded_at = perf_counter()
        ids, values, base = self.menu(observed, grid, calibration, check=check)
        if len(np.unique(ids)) != 64 or not np.isfinite(values).all() or ids[values.argmax()] != base:
            raise ValueError("Spatial decision changed the deployed K64 menu")
        head_at = perf_counter()
        use_reference = self.arm == POLICIES[1] and bool(ticks)
        selected, previous, compatible = base, -1, None
        _, pixels_layout, _ = features
        if use_reference:
            previous = self.previous(frames, ticks)
            current = self.tracker.run(ticks[-1], self.tracker.vocabulary[ids])
            compatible, valid = strict_mask(self.tracker, ticks, current, previous, ticks[-2].token)
            if not valid:
                raise ValueError("A complete causal history did not produce a valid strict reference")
            selected = int(ids[choose(values, compatible, BETA)])
        if self.arm == POLICIES[1]:
            self.visual.append((step, image, (*features, grid, calibration)))
        commands = self.tracker.vocabulary[selected]
        submitted = to_hugsim(commands, "action_head", .1)
        elapsed = perf_counter()-start
        self.step_index += 1
        return {
            "step": step, "choice": selected, "base_choice": base, "shortlist": ids.tolist(),
            "submitted": submitted.tolist(), "native_plan": commands.tolist(),
            "seed": action_seed(self.scenario, step, self.noise), "timestamp_us": frames[-1]["timestamp"],
            "reference": use_reference, "previous_action": previous,
            "previous_tick": step-HALF_SECOND if use_reference else None,
            "compatible_count": int(compatible.sum()) if compatible is not None else None,
            "calibration_sha256": signature(calibration), "camera_sha256": signature(image),
            "grid_layout": list(pixels_layout),
            "input_state_sha256": signature(observed["aux"]), "prefix_sha256": signature(observed["prefix"]),
            "menu_score_sha256": signature(values),
            "vlm_ms": 1000*(encoded_at-start), "head_ms": 1000*(head_at-encoded_at),
            "history_ms": 1000*(elapsed-head_at+start), "actor_ms": 1000*elapsed,
            "mechanical_reference_parity": check,
        }


def serve(fd, plan_path, runtime):
    with Connection(fd) as connection:
        try:
            policy = ActorPolicy(read(plan_path), runtime)
            import torch
            connection.send({"status": "READY", "torch": torch.__version__, "cuda": torch.version.cuda,
                             "device": torch.cuda.get_device_name(), "calibration": "runtime pinhole",
                             "strict_beta": BETA, "menu": 64})
            while True:
                op, *args = connection.recv()
                if op == "QUIT":
                    return
                if op == "BEGIN":
                    policy.begin(*args)
                    connection.send({"status": op})
                elif op == "STEP":
                    connection.send({"status": op, **policy.step(*args)})
                else:
                    raise ValueError(f"Unexpected actor command {op}")
        except BaseException:
            connection.send({"status": "ERROR", "error": traceback.format_exc()})
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd", type=int, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    serve(args.fd, args.plan, args.runtime)
