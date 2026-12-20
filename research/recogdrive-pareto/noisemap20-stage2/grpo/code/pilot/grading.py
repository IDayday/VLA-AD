"""Keep the official V1 column and the launcher Stage 3 training objective separate."""
import torch
from torch.distributions import Normal, kl_divergence
from sharing import distribution


def objective(h, plans, table):
    assert (
        h.use_trajectory_level_objective
        and h.trajectory_logprob_reduce == "discounted_mean"
    )
    assert h.reward_mode == "safe_diffgrpo" and h.safety_advantage_mode == "hard"
    assert (
        not h.use_gspo_ratio
        and not h.use_diversity_reward
        and not h.normalize_advantage_batch
    )
    assert not h.grpo_use_support_relative and h.gamma_denoising == 0.6
    assert (
        h.advantage_clip_abs == 0.0
        and h.grpo_sample_time == 16
        and h.reference_kl_coeff == 0.02
    )
    b, g = plans.shape[:2]
    _, nc, dac, progress, ttc, comfort, direction, _, _ = (
        table[..., :9].reshape(-1, 9).unbind(-1)
    )
    raw = nc * dac * (10 * progress + 5 * ttc + 2 * comfort) / 17.0
    c = dict(
        pdms=raw,
        no_at_fault_collisions=nc,
        drivable_area_compliance=dac,
        ego_progress=progress,
        time_to_collision_within_bound=ttc,
        history_comfort=comfort,
        driving_direction_compliance=direction,
    )
    rewards, gate, aux = h._compose_stage3_reward(raw, c, plans.flatten(0, 1), b, g)
    adv, weight, _ = h._compute_stage3_advantages(
        rewards.view(b, g), gate.view(b, g), aux
    )
    return adv * weight.repeat_interleave(g), rewards.view(b, g), gate.view(b, g)


def terms(h, x, z, chains, teacher):
    b, g = chains.shape[:2]
    all_ch = torch.cat([chains, teacher], dim=1)
    law = distribution(h, x, z, all_ch)
    with torch.no_grad():
        frozen = distribution(h.old_policy, x, z, chains)
    idx = torch.arange(b * (g + 1) * 5, device=chains.device).reshape(b, g + 1, 5)
    raw, anchor = idx[:, :g].reshape(-1), idx[:, g].reshape(-1)
    mu = Normal(law.loc[raw], law.scale[raw], validate_args=False)
    lp = law.log_prob(all_ch[:, :, 1:].reshape(-1, 8, 3))
    discount = (float(h.gamma_denoising) ** (4 - torch.arange(5, device=lp.device))).to(
        lp
    )
    actor = h._reduce_chain_logprobs(lp[raw], b, g, 5, discount)
    k = kl_divergence(mu, frozen).mean((1, 2)).view(-1, 5)
    kl = (k * (discount / discount.sum().clamp_min(1.0e-8))[None]).sum(1).mean()
    bc = -lp[anchor].clamp(-5, 2).mean((1, 2)).reshape(-1, 5).mean(1).mean()
    return actor, kl, bc


def loss(h, stats, adv):
    logp, kl, bc = stats
    pg = -(logp * adv).mean()
    return pg + h.reference_kl_coeff * kl + h._current_bc_coeff() * bc, pg, kl, bc
