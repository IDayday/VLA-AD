"""Keep the HUGSIM fast4 interface and carry the selected plan within each episode."""

from importlib.util import module_from_spec, spec_from_file_location
import math

from closed_policy import InertialPolicy


team = spec_from_file_location("team_hugsim_inertial_edge", "/mnt/data/hugsim/eval-ppu22/edge.py")
hugsim = module_from_spec(team)
team.loader.exec_module(hugsim)
COMMAND_TO_NAVSIM = (2, 0, 1)


class InertialHugsim(hugsim.Edge):
    def __init__(self, checkpoint):
        self.policy = InertialPolicy(checkpoint)
        self.processor = self.policy.processor
        self.bank = hugsim.install_resize_cache()

    def reset(self, scenario_id, seed):
        super().reset(scenario_id, seed)
        self.policy.reset()

    def predict(self, rgb, info, seed):
        prior = self.history[-1] if self.history else None
        native = self.item((self.index, rgb, info))
        speed = float(info["ego_velo"])
        now, pose, _ = self.history[-1]
        yaw_rate = 0.0
        if prior:
            yaw = pose[2] - prior[1][2]
            yaw_rate = math.atan2(math.sin(yaw), math.cos(yaw)) / ((now - prior[0]) / 1_000_000)
        path = self.policy.plan(native, (speed, 0.), (float(info["accelerate"]), speed * yaw_rate),
                                COMMAND_TO_NAVSIM[int(info["command"])], seed, pose, now)
        self.index += 1
        return path[:, :2]


def build(checkpoint):
    return InertialHugsim(checkpoint)
