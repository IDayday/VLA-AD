"""Trainable G64/scorer heads; the driving-pretrained prefix stays external/frozen."""
from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass
class ModelConfig:
    prefix_dim: int = 2560
    hidden_dim: int = 512
    ff_dim: int = 2048
    num_heads: int = 8
    generator_layers: int = 3
    scorer_layers: int = 3
    num_candidates: int = 64
    num_poses: int = 8
    interval: float = 0.5
    ego_dim: int = 8
    dropout: float = 0.1
    # Bounds are proposal initial values, not kinematic safety guarantees.
    residual_x: float = 10.0
    residual_y: float = 4.0
    residual_yaw: float = 0.5
    residual_activation: str = 'tanh'
    num_components: int = 6
    num_risks: int = 2
    scorer_head_fp32: bool = False
    scorer_compute_dtype: str = 'autocast'
    scorer_aggregation: str = 'direct'


def wrap_angle(x):
    return torch.atan2(torch.sin(x), torch.cos(x))


class SceneAdapter(nn.Module):
    """Separate trainable native-feature compression with explicit identities."""
    def __init__(self, c):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(c.prefix_dim), nn.Linear(c.prefix_dim, c.hidden_dim), nn.GELU(), nn.Linear(c.hidden_dim, c.hidden_dim))
        self.camera = nn.Embedding(4, c.hidden_dim)  # camera 3 denotes text
        self.time = nn.Embedding(5, c.hidden_dim)  # time 4 denotes text
        self.spatial = nn.Linear(2, c.hidden_dim)
        self.norm = nn.LayerNorm(c.hidden_dim)

    def forward(self, prefix, camera, time_index, spatial):
        # Cached and online inputs both enter before either learned compressor.
        h = self.project(prefix.detach())
        h = h + self.camera(camera) + self.time(time_index) + self.spatial(spatial)
        return self.norm(h)


class IndependentCrossBlock(nn.Module):
    """Each candidate reads the scene; no candidate reads another candidate."""
    def __init__(self, c):
        super().__init__()
        self.norm_q = nn.LayerNorm(c.hidden_dim)
        self.norm_scene = nn.LayerNorm(c.hidden_dim)
        self.cross = nn.MultiheadAttention(c.hidden_dim, c.num_heads, dropout=c.dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(c.hidden_dim)
        self.ff = nn.Sequential(nn.Linear(c.hidden_dim, c.ff_dim), nn.GELU(), nn.Dropout(c.dropout), nn.Linear(c.ff_dim, c.hidden_dim))
        self.drop = nn.Dropout(c.dropout)

    def forward(self, query, scene, mask):
        memory = self.norm_scene(scene)
        x = self.cross(self.norm_q(query), memory, memory, key_padding_mask=~mask, need_weights=False)[0]
        query = query + self.drop(x)
        return query + self.drop(self.ff(self.norm_ff(query)))


class CoordinateEncoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.interval = c.interval
        # x,y,sin(yaw),cos(yaw),vx,vy,ax,ay,yaw_rate,time = 10 channels.
        self.mlp = nn.Sequential(nn.Linear(c.num_poses * 10, c.ff_dim), nn.GELU(), nn.Linear(c.ff_dim, c.hidden_dim))
        self.ego = nn.Linear(c.ego_dim, c.hidden_dim)

    def forward(self, trajectories, ego):
        # Production training keeps G isolated. Read-only coordinate-gradient
        # probes opt in on their own frozen model instance, without SGD.
        tau = (trajectories if getattr(self, 'input_gradient_probe', False)
               else trajectories.detach()).float()
        b, k, t, _ = tau.shape
        xy0 = torch.zeros_like(tau[:, :, :1, :2])
        xy = torch.cat([xy0, tau[..., :2]], dim=-2)
        velocity = torch.diff(xy, dim=-2) / self.interval
        initial_v = ego[:, None, None, :2].expand(b, k, 1, 2).float()
        acceleration = torch.diff(torch.cat([initial_v, velocity], dim=-2), dim=-2) / self.interval
        yaw = tau[..., 2]
        yaw0 = torch.zeros_like(yaw[..., :1])
        yaw_rate = wrap_angle(torch.diff(torch.cat([yaw0, yaw], dim=-1), dim=-1)) / self.interval
        times = torch.arange(1, t + 1, device=tau.device, dtype=tau.dtype).view(1, 1, t, 1).expand(b, k, t, 1) * self.interval
        channels = torch.cat([tau[..., :2] / 50., yaw.sin()[..., None], yaw.cos()[..., None], velocity / 20., acceleration / 10., yaw_rate[..., None], times / 4.], dim=-1)
        return self.mlp(channels.flatten(-2).to(self.mlp[0].weight.dtype)) + self.ego(ego)[:, None]


class QwenDrive64Heads(nn.Module):
    def __init__(self, config: ModelConfig, anchors: torch.Tensor):
        super().__init__()
        c = self.config = config
        if c.residual_activation not in ('linear', 'tanh'):
            raise ValueError('residual_activation must be linear or tanh')
        if c.scorer_aggregation not in ('direct', 'factorized_v1'):
            raise ValueError('unknown learned scorer aggregation')
        if c.scorer_compute_dtype not in ('autocast', 'float32'):
            raise ValueError('scorer_compute_dtype must be autocast or float32')
        if anchors.shape != (c.num_candidates, c.num_poses, 3) or not torch.isfinite(anchors).all():
            raise ValueError('anchors must be finite [K,T,3] from the training split')
        self.register_buffer('anchors', anchors.float().clone())
        self.generator_scene = SceneAdapter(c)
        self.scorer_scene = SceneAdapter(c)
        self.queries = nn.Embedding(c.num_candidates, c.hidden_dim)
        self.anchor_encoder = nn.Linear(c.num_poses * 4, c.hidden_dim)
        self.generator_ego = nn.Linear(c.ego_dim, c.hidden_dim)
        layer = nn.TransformerDecoderLayer(c.hidden_dim, c.num_heads, c.ff_dim, c.dropout, activation='gelu', batch_first=True, norm_first=True)
        self.generator = nn.TransformerDecoder(layer, c.generator_layers, nn.LayerNorm(c.hidden_dim))
        self.residual = nn.Sequential(nn.Linear(c.hidden_dim, c.hidden_dim), nn.GELU(), nn.Linear(c.hidden_dim, c.num_poses * 3))
        # Begin at the train-only anchors, while shared head gradients are learned.
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        self.imitation = nn.Linear(c.hidden_dim, 1)
        self.coordinate_encoder = CoordinateEncoder(c)
        self.scorer = nn.ModuleList([IndependentCrossBlock(c) for _ in range(c.scorer_layers)])
        self.scorer_norm = nn.LayerNorm(c.hidden_dim)
        self.total_head = nn.Linear(c.hidden_dim, 1)
        self.component_head = nn.Linear(c.hidden_dim, c.num_components)
        self.risk_head = nn.Linear(c.hidden_dim, c.num_risks)
        scales = torch.tensor([c.residual_x, c.residual_y, c.residual_yaw])
        self.register_buffer('residual_scales', torch.linspace(1 / c.num_poses, 1, c.num_poses)[:, None] * scales)

    @staticmethod
    def _scene(module, batch):
        mask = batch['prefix_mask'].bool()
        if not mask.any(dim=-1).all():
            raise ValueError('each scene needs at least one valid prefix token')
        return module(batch['prefix'], batch['camera_id'], batch['time_id'], batch['spatial_xy']), mask

    def generate(self, batch, hidden_update=None, return_hidden=False):
        memory, mask = self._scene(self.generator_scene, batch)
        anchor_features = torch.cat([self.anchors[..., :2] / 50., self.anchors[..., 2:3].sin(), self.anchors[..., 2:3].cos()], dim=-1)
        q = self.queries.weight + self.anchor_encoder(anchor_features.flatten(-2))
        q = q[None] + self.generator_ego(batch['ego'])[:, None]
        h = self.generator(q, memory, memory_key_padding_mask=~mask)
        if hidden_update is not None:
            h = hidden_update(h, batch)
        raw = self.residual(h).reshape(h.shape[0], self.config.num_candidates, self.config.num_poses, 3)
        residual = raw if self.config.residual_activation == 'linear' else raw.tanh()
        trajectories = self.anchors[None] + residual * self.residual_scales
        trajectories = torch.cat([trajectories[..., :2], wrap_angle(trajectories[..., 2:3])], dim=-1)
        diagnostics = {'residual_normalized_abs_mean': residual.detach().abs().mean()}
        if self.config.residual_activation == 'tanh':
            diagnostics['residual_saturation'] = (residual.detach().abs() > .95).float().mean()
        result = {'trajectories': trajectories, 'imitation_logits': self.imitation(h).squeeze(-1), **diagnostics}
        if return_hidden:
            result['generator_hidden'] = h.detach()
        return result

    def score_trajectories(self, batch, trajectories):
        if self.config.scorer_compute_dtype == 'float32':
            with torch.autocast(device_type=trajectories.device.type, enabled=False):
                observed = {key: value.float() if value.is_floating_point() else value
                            for key, value in batch.items()}
                return self._score_trajectories(observed, trajectories.float())
        return self._score_trajectories(batch, trajectories)

    def _score_trajectories(self, batch, trajectories):
        memory, mask = self._scene(self.scorer_scene, batch)
        h = self.coordinate_encoder(trajectories, batch['ego'])
        for layer in self.scorer:
            h = layer(h, memory, mask)
        h = self.scorer_norm(h)
        if self.config.scorer_aggregation == 'factorized_v1':
            components = self.component_head(h)
            with torch.autocast(device_type=h.device.type, enabled=False):
                values = components.float().sigmoid()
                # Canonical V1 weights: NC*DAC*(5*EP+5*TTC+2*comfort)/12.
                # Driving direction is an auxiliary target (V1 weight0).
                scores = values[..., 0] * values[..., 1] * (
                    5 * values[..., 4] + 5 * values[..., 3] + 2 * values[..., 5]) / 12
                total = torch.logit(scores.clamp(1e-6, 1 - 1e-6))
            return {'score_logits': total, 'scores': scores, 'component_logits': components,
                    'risk_logits': self.risk_head(h)}
        if self.config.scorer_head_fp32:
            # Keep the final ranking resolution when BF16 sigmoid rounds
            # nearby high probabilities to the same representable value.
            with torch.autocast(device_type=h.device.type, enabled=False):
                total = self.total_head(h.float()).squeeze(-1)
        else:
            total = self.total_head(h).squeeze(-1)
        return {'score_logits': total, 'scores': total.sigmoid(), 'component_logits': self.component_head(h), 'risk_logits': self.risk_head(h)}

    def set_phase(self, phase):
        if phase not in ('generator', 'scorer'):
            raise ValueError(phase)
        scorer_parts = (self.scorer_scene, self.coordinate_encoder, self.scorer, self.scorer_norm, self.total_head, self.component_head, self.risk_head)
        self.requires_grad_(phase == 'generator')
        for module in scorer_parts:
            module.requires_grad_(phase == 'scorer')
        if self.config.scorer_aggregation == 'factorized_v1':
            self.total_head.requires_grad_(False)
        self.train()
        if phase == 'scorer':
            for module in (self.generator_scene, self.queries, self.anchor_encoder, self.generator_ego, self.generator, self.residual, self.imitation):
                module.eval()

    def forward(self, batch, selection='scorer'):
        if 'candidate_trajectories' in batch:
            if selection != 'scorer':
                raise ValueError('precomputed candidates are only used for scorer training')
            outputs = {'trajectories': batch['candidate_trajectories'].detach()}
        else:
            outputs = self.generate(batch)
        if selection == 'scorer':
            outputs.update(self.score_trajectories(batch, outputs['trajectories']))
            index = outputs['scores'].argmax(-1)
        elif selection == 'imitation':
            index = outputs['imitation_logits'].argmax(-1)
        else:
            raise ValueError(selection)
        outputs['selected_index'] = index
        outputs['trajectory'] = outputs['trajectories'][torch.arange(index.shape[0], device=index.device), index]
        return outputs

    def configuration(self):
        return asdict(self.config)
