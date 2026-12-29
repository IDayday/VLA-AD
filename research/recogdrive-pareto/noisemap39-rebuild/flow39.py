"""Native-control flow exploration with full-rank, time-correlated Gaussian laws.

Time runs from noise (0) to control (1), matching the released Edge vector field.
This is an R39 proposed sampler, not an unchanged Flow-GRPO implementation.
Continuous-time marginal equivalence requires the exact interpolant velocity;
it is not an exactness claim about learned fields or ten Euler steps.
"""
import math
import torch
from torch.distributions import LowRankMultivariateNormal


def coherent_basis(steps, channels, harmonics=2, *, device=None, dtype=torch.float32):
    time = torch.arange(steps, device=device, dtype=dtype) + .5
    columns = [torch.ones(steps, device=device, dtype=dtype) / math.sqrt(steps)]
    columns += [math.sqrt(2 / steps) * torch.cos(math.pi * n * time / steps)
                for n in range(1, harmonics + 1)]
    temporal = torch.stack(columns, dim=1)
    return torch.kron(temporal, torch.eye(channels, device=device, dtype=dtype))


def transition(x, velocity, t, dt, *, eta, correlation, basis):
    """Euler law; sum log density over ALL coordinates, never mean over them.

Q(t)=2 eta (1-t) M, M=(I+rho B B')/(1+rho rank(B)/D).
For the linear flow interpolant, score=(t v-x)/(1-t), so drift is
v+eta M(t v-x). The structured term is in the learned control generation
chain. No final Cartesian trajectory is edited.
"""
    if not 0 <= t < 1 or dt <= 0 or t + dt > 1 + 1e-7 or eta <= 0 or correlation < 0:
        raise ValueError("A stochastic transition needs positive variance inside [0,1].")
    flat, v = x.flatten(1).float(), velocity.flatten(1).float()
    b = basis.to(device=x.device, dtype=torch.float32)
    dimension, rank = b.shape
    normalization = 1 + correlation * rank / dimension
    residual = t * v - flat
    corrected = (residual + correlation * (residual @ b) @ b.T) / normalization
    mean = flat + dt * (v + eta * corrected)
    variance = 2 * eta * (1 - t) * dt / normalization
    diagonal = torch.full_like(mean, variance)
    factor = (b * math.sqrt(variance * correlation)).expand(len(flat), -1, -1)
    return LowRankMultivariateNormal(mean, factor, diagonal)


def sample_transition(law, shape, generator):
    """Use only the passed generator and retain both low-rank and white noise."""
    white = torch.randn(law.loc.shape, device=law.loc.device, dtype=law.loc.dtype, generator=generator)
    rank_noise = torch.randn((*law.loc.shape[:-1], law.cov_factor.shape[-1]),
                             device=law.loc.device, dtype=law.loc.dtype, generator=generator)
    value = law.loc + law.cov_diag.sqrt() * white + (law.cov_factor @ rank_noise[..., None]).squeeze(-1)
    return value.reshape(shape), law.log_prob(value)


def hierarchical_advantages(rewards):
    """[scene, iid request draw, independent conditional rollout].

Conditional leave-one-out baselines exclude the current noise draw. Router
leave-one-out baselines exclude the entire current request draw. No sample
standard deviation, per-group selection or success-only filtering is used.
"""
    requests, samples = rewards.shape[-2:]
    if requests < 2 or samples < 2:
        raise ValueError("Both hierarchical axes require independent replicates.")
    reward = rewards.detach()
    action = reward - (reward.sum(-1, keepdim=True) - reward) / (samples - 1)
    mean = reward.mean(-1)
    router = mean - (mean.sum(-1, keepdim=True) - mean) / (requests - 1)
    return action, router


def clipped_objective(logp, old_logp, advantage, clip):
    ratio = (logp - old_logp.detach()).exp()
    fixed = advantage.detach()
    return torch.minimum(ratio * fixed, ratio.clamp(1 - clip, 1 + clip) * fixed).mean()
