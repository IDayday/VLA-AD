"""A causal 64-proposal Edge action head with independently learned decision scores."""
import torch
from torch import nn
from torch.nn import functional as F


WIDTH = 192
SLOTS = 64


def features(aux):
    x = aux.float()
    return torch.cat([x.new_ones((len(x), 1)), x[:, :12] / 8, x[:, 12:16],
                      x[:, 16:20] / 5, (-2 * x[:, 8:9]) * x[:, 16:17] / 4,
                      (x[:, 16:17] / 10).square()], dim=-1)


def encode(poses):
    x, y, h = poses.float().unbind(-1)
    return torch.stack([x / 5, y / 2, 1.5 * h.sin(), 1.5 * (h.cos() - 1)], -1)


def decode(p):
    h = torch.atan2(p[..., 2], p[..., 3] + 1.5)
    return torch.stack([p[..., 0] * 5, p[..., 1] * 2, h], -1)


def anchors(aux, poses):
    x = features(aux).double()
    y = encode(poses).double().flatten(1)
    gram = x.T @ x
    ridge = torch.clamp(gram.diagonal(), min=len(x) * 1e-5) * .01
    ridge[0] = 1e-7
    return torch.linalg.solve(gram + torch.diag(ridge), x.T @ y).float().reshape(x.shape[1], SLOTS, 8, 4)


class ProposalHead(nn.Module):
    def __init__(self, motion_templates):
        super().__init__()
        self.register_buffer("motion_templates", motion_templates)
        self.camera = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, WIDTH))
        self.spatial = nn.Parameter(torch.randn(1, 132, WIDTH) * .02)
        self.last = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, WIDTH))
        self.ego = nn.Sequential(nn.Linear(motion_templates.shape[0], WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.queries = nn.Parameter(torch.randn(1, SLOTS, WIDTH) * .08)
        self.template_embedding = nn.Sequential(nn.Linear(32, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.read = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.self_attention = nn.TransformerEncoderLayer(WIDTH, 4, 3 * WIDTH, dropout=0., activation="gelu",
                                                           norm_first=True, batch_first=True)
        self.motion = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, 32))
        self.value = nn.Sequential(nn.LayerNorm(WIDTH + 32), nn.Linear(WIDTH + 32, WIDTH), nn.GELU(), nn.Linear(WIDTH, 2))
        nn.init.normal_(self.motion[-1].weight, std=.003)
        nn.init.zeros_(self.motion[-1].bias)

    def forward(self, z, query, aux):
        state = features(aux)
        template = (state @ self.motion_templates.flatten(1)).reshape(len(state), SLOTS, 8, 4)
        context = self.camera(z.float()) + self.spatial
        latent = self.queries + (self.last(query.float()) + self.ego(state))[:, None] + self.template_embedding(template.flatten(-2))
        latent = self.self_attention(latent + self.read(latent, context, context, need_weights=False)[0])
        estimate = template.float() + self.motion(latent).float().reshape(len(state), SLOTS, 8, 4)
        actual = decode(estimate)
        logits = self.value(torch.cat([latent, encode(actual).flatten(-2)], -1)).float()
        return actual, logits


def loss(method, predictions, logits, targets, top, teacher_value, real_value):
    mse = F.smooth_l1_loss(encode(predictions), encode(targets), reduction="none", beta=.2).mean((-1, -2))
    chosen = mse.gather(1, top.long()).mean()
    pose = chosen if method == "winner" else .5 * (mse.mean() + chosen)
    scores = real_value if method == "set-native" else teacher_value
    # Values share the same [0,1] scale and higher scores are preferred in both columns.
    absolute = F.binary_cross_entropy_with_logits(logits, scores)
    ranking = -(F.softmax(scores / .08, dim=1) * F.log_softmax(logits.sigmoid() / .08, dim=1)).sum(1).mean()
    return pose + .30 * absolute + .15 * ranking
