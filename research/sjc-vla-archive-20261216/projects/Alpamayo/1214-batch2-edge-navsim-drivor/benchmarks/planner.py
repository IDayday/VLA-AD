"""Use the trained generator and scorer with simulator observations."""

from pathlib import Path

import numpy as np
import torch

from alpamayo2edge_sft.processor import Alpamayo2EdgeCollator, Alpamayo2EdgeProcessor
from assets import GROUPS, V2_GROUPS, read
from data import to_device
from model import Planner, ranking
from train import load_state


BOUNDS = {c: (163840, 196608) if c in (1, 6) else (81920, 98304) for c in (0, 1, 2, 3, 5, 6)}
OPTIONS = dict(components_order=["image", "traj_history", "nav_instruction", "prompt", "traj_future"],
               components_prompt=["traj_future"], label_components=["traj_future"], generation_mode=True)


class SimulatorPlanner:
    def __init__(self, checkpoint, device="cuda:0"):
        torch.set_num_threads(1)
        self.device = torch.device(device)
        checkpoint = Path(checkpoint)
        proof = read(checkpoint / "accepted.json")
        state = torch.load(checkpoint / "state.pt", map_location="cpu", weights_only=False)
        self.group = proof["group"]
        assert proof["status"] == "PASS" and self.group in GROUPS
        assert (proof["epoch"], self.group) == (state["epoch"], state["group"])
        self.model = Planner(self.group).eval()
        load_state(self.model, state["model"])
        del state
        self.model.to(self.device)
        self.processor = Alpamayo2EdgeProcessor(self.model.edge.config)
        self.collator = Alpamayo2EdgeCollator(self.model.edge.config, 8192, False)

    def item(self, sample, token, t0):
        sample["camera_pixel_bounds"] = BOUNDS
        return dict(clip_id=token, requested_t0_us=t0, t0_us=t0,
                    tokenized_data=self.processor.preprocess(sample, **OPTIONS),
                    ego_history_xyz=sample["ego_history_xyz"].reshape(1, 20, 3),
                    ego_history_rot=sample["ego_history_rot"].reshape(1, 20, 3, 3))

    @torch.inference_mode()
    def predict(self, item, velocity, acceleration, command, seed):
        native = self.collator([item])
        command_values = np.eye(4, dtype=np.float32)[int(command)]
        ego = torch.tensor([[0., 0., 0., *velocity, *acceleration, *command_values]], dtype=torch.float32)
        assert ego.shape == (1, 11) and torch.isfinite(ego).all()
        batch = to_device(dict(tokenized=native["tokenized_data"], history=native["traj_data"],
                               ego=ego, cameras=torch.empty(0, dtype=torch.long),
                               times=torch.empty(0, dtype=torch.long), target=None), self.device)
        torch.manual_seed(int(seed))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            paths, scores = self.model(batch)
        index = int(ranking(scores[self.group][0], self.group in V2_GROUPS).argmax())
        selected = paths[0, index].float().cpu().numpy()
        if selected.shape != (8, 3) or not np.isfinite(selected).all():
            raise ValueError("Invalid simulator trajectory")
        return selected
