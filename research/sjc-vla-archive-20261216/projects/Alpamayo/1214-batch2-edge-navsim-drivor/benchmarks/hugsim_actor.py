"""Use the team HUGSIM camera and pose preprocessing with the trained planner."""

from importlib.util import module_from_spec, spec_from_file_location
import math

from planner import SimulatorPlanner


team = spec_from_file_location("team_hugsim_edge", "/mnt/data/hugsim/eval-ppu22/edge.py")
hugsim = module_from_spec(team)
team.loader.exec_module(hugsim)
COMMAND_TO_NAVSIM = (2, 0, 1)


class HugsimActor(hugsim.Edge):
    def __init__(self, checkpoint):
        self.policy = SimulatorPlanner(checkpoint)
        self.processor = self.policy.processor
        self.bank = hugsim.install_resize_cache()

    def predict(self, rgb, info, seed):
        prior = self.history[-1] if self.history else None
        native = self.item((self.index, rgb, info))
        speed = float(info["ego_velo"])
        yaw_rate = 0.0
        if prior:
            now, pose, _ = self.history[-1]
            yaw = pose[2] - prior[1][2]
            yaw_rate = math.atan2(math.sin(yaw), math.cos(yaw)) / ((now - prior[0]) / 1_000_000)
        track = self.policy.predict(native, (speed, 0.0),
                                    (float(info["accelerate"]), speed * yaw_rate),
                                    COMMAND_TO_NAVSIM[int(info["command"])], seed)
        self.index += 1
        return track[:, :2]


def build(checkpoint):
    return HugsimActor(checkpoint)
