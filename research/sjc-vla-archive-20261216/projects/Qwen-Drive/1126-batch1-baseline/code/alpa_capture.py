"""Record native Qwen turns and bind them to the AlpaSim ASL input stream."""

import argparse
from contextvars import ContextVar
import logging
import math
from pathlib import Path
import re

from alpasim_driver import main as server
from alpasim_driver.schema import DriverConfig
from alpasim_plugins.plugins import models
from omegaconf import OmegaConf

from alpasim_driver_qwen import QwenAlpaSim
from audit import RecordedPolicy
from batch_contract import encode
from policy import CAMERA_VIEWS, CAMERAS, FRAME_OFFSETS_US, HEADS, HISTORY_OFFSETS_US

active_job = ContextVar("active_job")


NAVIGATION_RECIPE = "active_5s_min10m"


def native_command(text, *, remaining_distance_m=None, speed_mps=None):
    # Route metadata is retained verbatim in the record. The released Qwen
    # prompt takes only three classes, which cannot encode distances or exits.
    if remaining_distance_m is not None:
        if speed_mps is None or not all(math.isfinite(v) for v in (speed_mps, remaining_distance_m)):
            raise ValueError("Invalid current speed or V5 maneuver distance")
        if remaining_distance_m > max(10.0, speed_mps * 5.0):
            return "straight"
    prefix = text.lower().split(" onto ", 1)[0]
    direction = re.search(r"\b(left|right)\b", prefix)
    if direction:
        return direction.group(1)
    if "u-turn" in prefix:
        return "left"  # V5 26.01 contains U_TURN_LEFT only.
    return "straight"


class CapturingDriver(server.EgoDriverService):
    def _run_batch(self, batch):
        job, = batch
        scope = active_job.set(job)
        try:
            return super()._run_batch(batch)
        finally:
            active_job.reset(scope)


class CapturingAlpa(QwenAlpaSim):
    @classmethod
    def from_config(cls, model_cfg, device, camera_ids, context_length, output_frequency_hz):
        if (tuple(camera_ids), context_length, output_frequency_hz) != (CAMERAS, 4, 10):
            raise ValueError("Unexpected Qwen temporal or camera configuration")
        path = Path(model_cfg.checkpoint_path)
        head = {directory: head for head, directory in HEADS.items()}[path.name]
        return cls(RecordedPolicy(head, weights=path.parent, device=device))

    def predict(self, observation):
        job = active_job.get()
        navigation = observation.navigation
        text = navigation.instruction_text if navigation is not None else ""
        distance = navigation.debug_info.remaining_distance_m if navigation is not None else None
        command = native_command(text, remaining_distance_m=distance, speed_mps=observation.speed)
        scene, pose, at = self._scene(observation, command)
        if at > job.timestamp_us or any(item.timestamp_us > job.timestamp_us
                                        for item in observation.ego_pose_history):
            raise ValueError("Received an observation beyond the AlpaSim decision time")
        selected_times = {
            view: [max(stamp for stamp, _ in observation.camera_images[camera] if stamp <= at + offset)
                   for offset in FRAME_OFFSETS_US]
            for view, camera in zip(CAMERA_VIEWS, CAMERAS, strict=True)
        }
        action_seed = observation.inference_seed
        session = job.session
        step = action_seed - session.seed
        (plan, turn), = self.policy.recorded(scene, (action_seed,))[0].values()
        row = {"sample_id": f"alpasim/{session.debug_scene_id}/{self.policy.head}/{session.seed}/{step}",
               "scene": session.debug_scene_id, "split": "eval875", "session_uuid": session.uuid,
               "model": self.policy.head, "seed": session.seed, "decision_step": step,
               "timestamp_us": job.timestamp_us, "camera_anchor_us": at,
               "input": {"source": "rollout.asl", "camera_ids": dict(zip(CAMERA_VIEWS, CAMERAS, strict=True)),
                         "camera_timestamps_us": selected_times, "pose_timestamps_us":
                             list(dict.fromkeys(pose.timestamp_us for pose in observation.ego_pose_history)),
                         "history_offsets_us": HISTORY_OFFSETS_US.tolist(),
                         "navigation_v5": text, "navigation_recipe": NAVIGATION_RECIPE,
                         "navigation_remaining_distance_m": distance, "navigation_speed_mps": observation.speed,
                         "navigation_status": navigation.debug_info.status if navigation is not None else None,
                         "navigation_timestamp_us":
                             navigation.timestamp_us if navigation is not None else None,
                         "nav_command": int(scene.nav_command), "driving_command": scene.driving_command.tolist()},
               "native_trajectory": plan.tolist(), "source_hz": 10,
               "submitted_trajectory_ref": {"source": "rollout.asl", "entry": "driver_return",
                                            "nonempty_return_index": step}, **turn}
        with (self.capture_dir / f"{session.uuid}.jsonl").open("ab") as stream:
            stream.write(encode(row) + b"\n")
        return self._prediction(plan, turn["reasoning"], at, pose)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("port")
    args = parser.parse_args()
    CapturingAlpa.capture_dir = args.capture
    args.capture.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.merge(OmegaConf.structured(DriverConfig), OmegaConf.load(args.config),
                          {"port": int(args.port.removeprefix("port="))})
    logging.basicConfig(level=logging.INFO)
    models.get_available()["qwen_drive"] = CapturingAlpa
    server.EgoDriverService = CapturingDriver
    server.serve(cfg)


if __name__ == "__main__":
    main()
