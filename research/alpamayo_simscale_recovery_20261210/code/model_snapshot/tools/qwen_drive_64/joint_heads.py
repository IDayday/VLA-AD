"""Simultaneous G/S head graph, separate from the running phased baseline."""
from navsim.agents.qwen_drive_64.model import QwenDrive64Heads


class JointQwenDrive64Heads(QwenDrive64Heads):
    def set_joint_training(self):
        self.requires_grad_(True)
        self.train()

    def forward(self, batch):
        if 'candidate_trajectories' in batch:
            raise ValueError('joint training generates its current candidates; fixed-bank replacement is forbidden')
        outputs = self.generate(batch)
        # CoordinateEncoder stops gradients through coordinates. Both heads
        # still read the same current observed scene, through separate adapters.
        outputs.update(self.score_trajectories(batch, outputs['trajectories']))
        return outputs
