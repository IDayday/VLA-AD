"""Change only the terminal longitudinal noise coordinate. Never condition on rewards."""

import torch


def reflect(m, mu, std, z):
    # A longitudinal displacement in physical units has different scales in normalized x and y.
    a = m.denorm_odo(mu)[..., 2]
    t = (torch.arange(1, 9, dtype=mu.dtype, device=mu.device) / 8) ** 2
    xy = torch.stack([a.cos() / 33.37, a.sin() / 21.0, torch.zeros_like(a)], -1)
    d = (xy * t[None, :, None]) / std
    d = d / d.flatten(1).norm(dim=1)[:, None, None]
    return z - 2 * (z * d).sum((1, 2), keepdim=True) * d
