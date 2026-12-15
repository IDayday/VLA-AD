"""Keep calibrated vision and the action head fixed while varying sampled trajectory geometry."""

import torch

from spatial_vlm_head import SpatialActionHead


READ_MODES = ('projected', 'command', 'global', 'mirrored')


class SpatialGeometryHead(SpatialActionHead):
    def __init__(self, cfg, cells, table, device, read_geometry):
        if read_geometry not in READ_MODES:
            raise ValueError(f'Unknown camera sampling geometry {read_geometry}')
        super().__init__(cfg, cells, table, device, 'projected' if read_geometry == 'command' else read_geometry)
        self.read_geometry = read_geometry

    def fine_scores(self, spatial, summary, aux, ids):
        slots, features, calibration = spatial
        commands = self.poses[ids]
        executed = self.tracker(aux[:, 16], aux[:, 18], ids)
        motion = torch.cat([self.geometry_features(commands), self.geometry_features(executed)], dim=-1)
        action = self.action_embed(motion.flatten(2))
        attended = self.norm1(action + self.cross1(action, slots, slots, need_weights=False)[0])
        # The intervention changes only the ground path sampled in the image.
        # All arms retain both command and execution geometry in the action head.
        sampled_geometry = commands if self.read_geometry == 'command' else executed
        evidence = self.spatial_read(attended, features, calibration, sampled_geometry)
        attended = self.local_norm(attended + evidence)
        return self.fine(torch.cat([attended, summary[:, None].expand(-1, ids.shape[1], -1)], dim=-1))
