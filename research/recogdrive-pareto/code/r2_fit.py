from r2_policy import A, np
import torch
from torch import nn


def features(p, st, his, latent):
    n = len(p)
    velocity = (
        np.diff(
            np.concatenate([np.zeros((n, 1, 2), np.float32), p[:, :, :2]], 1), axis=1
        )
        * 2
    )
    speed = np.linalg.norm(velocity, axis=2)
    dist = np.linalg.norm(p[:, -1, :2], axis=1)
    tang = np.stack([np.cos(p[:, :, 2]), np.sin(p[:, :, 2])], 2)
    slip = velocity[:, :, 0] * tang[:, :, 1] - velocity[:, :, 1] * tang[:, :, 0]
    curvature = np.diff(p[:, :, 2], axis=1)
    x = np.column_stack(
        [
            st,
            his,
            p.reshape(n, -1),
            speed,
            slip,
            curvature,
            dist,
            np.log1p(dist),
            abs(p[:, -1, 1]),
            abs(p[:, -1, 2]),
            speed.mean(1),
            speed.std(1),
            speed.min(1),
            speed.max(1),
            speed[:, -2:].mean(1),
            speed[:, :2].mean(1),
            dist - 4 * st[:, 4],
            (dist + 1) / (np.maximum(0.0, 4 * st[:, 4]) + 1),
            abs(curvature).max(1),
            np.linalg.norm(slip, axis=1),
        ]
    )
    x = x.astype(np.float32)
    return x, latent.astype(np.float32)


def utility(v, c):
    # All candidates use the actual simulation. Give extra weight to lost NC, DAC, TTC and comfort.
    p, n, d, e, t, k, ddc = np.moveaxis(v, -1, 0)
    risk = (1.0 - n * d) + 0.55 * (1.0 - t) + 0.40 * (1.0 - k) + 0.15 * (1.0 - ddc)
    return p - c * risk


class Policy(nn.Module):
    def __init__(self, d, l):
        super().__init__()
        self.g = nn.Sequential(nn.Linear(d, 96), nn.SiLU(), nn.LayerNorm(96))
        self.z = nn.Sequential(nn.Linear(l, 48), nn.SiLU(), nn.LayerNorm(48))
        self.head = nn.Sequential(nn.Linear(144, 96), nn.SiLU(), nn.Linear(96, 16))
        self.value = nn.Linear(144, 16)
        self.register_buffer("prior", torch.tensor(-0.22 * np.abs(A)))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, z):
        features = torch.cat([self.g(x), self.z(z) * 0.55], 1)
        return self.head(features) + self.prior, self.value(features)


def normalize(x, m, s):
    return np.clip((x - m) / s, -5.0, 5.0).astype(np.float32)


def net_predict(models, x, z, device="cpu"):
    with torch.no_grad():
        values = []
        for m in models:
            model = m.to(device)
            out = [
                model(
                    torch.as_tensor(x[i : i + 512], device=device),
                    torch.as_tensor(z[i : i + 512], device=device),
                )[0]
                .softmax(-1)
                .cpu()
                .numpy()
                for i in range(0, len(x), 512)
            ]
            values.append(np.concatenate(out))
            model.cpu()
        return np.mean(values, 0)


def get_x(data):
    return features(data["plan"], data["st"], data["his"], data["latent"])


def decide(probs, method="mode"):
    if method == "mode":
        return probs.argmax(1)
    if method == "mean":
        return abs((probs @ A)[:, None] - A[None, :]).argmin(1)
    raise ValueError(method)
