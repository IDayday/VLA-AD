"""Register the selected DrivoR planner with the NavSafe evaluator."""

import os
from pathlib import Path
import tempfile

import numpy as np

from navsafe.policy.registry import register_policy
from navsafe.policy.sensor.utils.frames import crop_to_navsim_aspect, renderer_bgr_to_rgb
from navsafe.policy.sensor.vla_client import EgoPoseHistory, VLASubprocessClient, local_velocity_acceleration, navsim_command_one_hot, vla_python
from navsafe.policy.sensor_policy import SensorPolicy
from navsafe.utils.camera_utils import NAVSIM_CAM_CONFIGS


CAMERAS = ("CAM_L0", "CAM_F0", "CAM_R0", "CAM_L2", "CAM_R2")


@register_policy("alpamayo_edge_drivor")
class EdgeInertial(SensorPolicy):
    def __init__(self, checkpoint_path, **kwargs):
        super().__init__(checkpoint_path, **kwargs)
        self.history = EgoPoseHistory()
        self.scratch = tempfile.TemporaryDirectory(prefix="edge1214-drivor-navsafe-", dir="/dev/shm")
        self.client = None

    def load_model(self):
        script = Path(__file__).resolve().with_name("navsafe_server.py")
        evaluator_libs = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = os.environ["SFT_NAVSAFE_NATIVE_LIBS"]
        try:
            self.client = VLASubprocessClient(vla_python(), str(script),
                                              [self.checkpoint_path])
        finally:
            os.environ["LD_LIBRARY_PATH"] = evaluator_libs
        self.model = self.client

    def get_camera_configs(self):
        return {name: NAVSIM_CAM_CONFIGS[name] for name in CAMERAS}

    def prepare_input(self, images, ego_state, scenario_data, frame_id):
        self.history.update(ego_state, frame_id)
        missing = [name for name in CAMERAS if images.get(name) is None or not np.any(images[name])]
        if missing:
            raise RuntimeError(f"Missing or black NavSafe cameras at frame {frame_id}: {missing}")
        frames = [renderer_bgr_to_rgb(crop_to_navsim_aspect(images[name])) for name in CAMERAS]
        payload = Path(self.scratch.name) / "rgb.npy"
        np.save(payload, np.stack(frames))
        command = int(np.argmax(navsim_command_one_hot(ego_state)))
        velocity, acceleration = local_velocity_acceleration(ego_state)
        return dict(images=str(payload), history=self.history.local_history(), command=command,
                    velocity=velocity.tolist(), acceleration=acceleration.tolist(),
                    pose=[*map(float, ego_state["position"][:2]), float(ego_state["heading"])],
                    scenario=os.environ["SFT_NAVSAFE_SCENE"], frame=int(frame_id), seed=int(os.environ["NAVSAFE_EVAL_SEED"]))

    def run_inference(self, model_input):
        if self.client is None:
            raise RuntimeError("NavSafe Edge inference requires model initialization")
        return self.client.request(model_input)

    def parse_output(self, model_output, ego_state):
        trajectory = np.asarray(model_output["trajectory"], dtype=np.float32)
        if trajectory.shape != (8, 3) or not np.isfinite(trajectory).all():
            raise RuntimeError("Unexpected NavSafe Edge trajectory")
        return dict(trajectory=trajectory[:, [1, 0]], heading=trajectory[:, 2])

    def get_waypoint_dt(self):
        return 0.5

    def get_trajectory_time_horizon(self):
        return 4.0
