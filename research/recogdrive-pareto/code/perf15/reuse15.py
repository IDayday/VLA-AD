"""Joint loss on the locked no-dropout trajectory configuration. Each scene keeps its own Pareto normalization."""

import sys
from pathlib import Path

V = Path(__file__).resolve().parent
sys.path.insert(0, str(V.parent / "speed15"))
from joint_overlap15 import *
from torch.distributions import Normal, kl_divergence


def slice_dist(dist, s):
    return Normal(dist.loc[s], dist.scale[s], validate_args=False)


def preference(di, dr, o):
    orig = o["ch"][8:, -1]

    def delta(d):
        last = slice_dist(d, slice(44, 60, 5))
        return (last.log_prob(o["other"]) - last.log_prob(orig)).sum((1, 2))

    sign = o["sign"]
    return (
        torch.nn.functional.softplus(-0.5 * (delta(di) - delta(dr)) * sign) * sign.abs()
    ).mean()


def advantage(m, o):
    assert o["n"] == 12 and o["ch"].shape == (12, 6, 8, 3)
    b = m._reshape_components_for_group(o["c"], 1, 12)
    a, w, aux = m._compute_core_pareto_advantages(
        o["s"].view(1, 12), b, o["p"].reshape(1, 12, 8, 3), o["ref"], o["t"]
    )
    valid = aux["core_pareto_valid_mask"].flatten().bool()
    ep = aux["core_pareto_ep_floor_ok_mask"].flatten().bool()
    assert torch.equal(valid, o["valid"]) and torch.equal(valid & ep, o["eligible"])
    adv = a * w.repeat_interleave(12)
    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp(min=1.0e-6)
    return adv.clamp(-m.advantage_clip_abs, m.advantage_clip_abs)


class SharedJoint(nn.Module):
    def __init__(self, m, head):
        super().__init__()
        self.planner = m
        self.local = head
        assert (
            m.use_core_pareto_grpo
            and m.use_trajectory_level_objective
            and not m.use_gspo_ratio
        )
        assert (
            not getattr(m, "grpo_use_support_relative", False)
            and m.normalize_advantage_batch
            and m.advantage_clip_abs == 5.0
        )
        assert not m.config.use_expert_features and not m.use_diversity_reward
        assert not getattr(getattr(m, "offline_rl_cfg", None), "enabled", False)
        assert m.reference_kl_chunk_size == 16 and m.reference_kl_coeff == 0.02
        assert all(
            d.p == 0 for d in m.modules() if isinstance(d, nn.Dropout) and d.training
        )

    def forward(self, obs, seeds, bc):
        m = self.planner
        g = 12
        m.set_frozen_modules_to_eval_mode()
        m.old_policy.eval()
        assert len(obs) == len(seeds) and len(obs) in (1, 2, 4)
        adv = [advantage(m, o) for o in obs]
        h = torch.cat([o["h"] for o in obs])
        hist = torch.cat([o["a"].his_traj for o in obs])
        status = torch.cat([o["a"].status_feature for o in obs])
        chains = torch.cat([o["ch"] for o in obs])
        rep = lambda a: a.repeat_interleave(g, 0)
        args = (rep(h), rep(hist), rep(status), chains)
        # One differentiable distribution for the chain log-likelihood, KL and final-step pair.
        current = m._chain_transition_distribution(*args)
        teacher = []
        with torch.no_grad():
            frozen = m.old_policy._chain_transition_distribution(*args)
            for o, seed in zip(obs, seeds):
                torch.manual_seed(seed + 1500000)
                a = o["a"]
                x, _ = m.old_policy.sample_chain(
                    o["h"],
                    a.his_traj,
                    a.status_feature,
                    deterministic=False,
                    action_input=a,
                )
                teacher.append(x)
        bc_lp = m.get_logprobs(h, hist, status, torch.cat(teacher), deterministic=False)
        discount = (
            float(m.gamma_denoising) ** (5 - torch.arange(5, device=h.device) - 1)
        ).to(adv[0])
        stats = []
        losses = []
        for i, o in enumerate(obs):
            s = slice(i * 60, (i + 1) * 60)
            cur, old = slice_dist(current, s), slice_dist(frozen, s)
            lp = cur.log_prob(o["ch"][:, 1:].reshape(60, 8, 3))
            pg = -(m._reduce_chain_logprobs(lp, 1, 12, 5, discount) * adv[i]).mean()
            kl = kl_divergence(cur, old).mean((1, 2)).reshape(12, 5)
            if m.trajectory_logprob_reduce == "discounted_mean":
                kl = (
                    kl * (discount / discount.sum().clamp(min=1.0e-8)).view(1, 5)
                ).sum(1)
            else:
                assert m.trajectory_logprob_reduce == "mean"
                kl = kl.mean(1)
            kl = kl.mean().to(pg)
            bc_loss = (
                -bc_lp[i * 5 : (i + 1) * 5]
                .clamp(-5, 2)
                .view(-1, 5, 8, 3)
                .mean(dim=[1, 2, 3])
                .mean()
            )
            main = pg + m.reference_kl_coeff * kl + m._current_bc_coeff(bc) * bc_loss
            pair = preference(cur, old, o)
            local = self.local.objective(o["x"], o["r"])
            losses.append(main + 0.01 * pair + local)
            stats.append(
                torch.stack(
                    [
                        main,
                        pg,
                        bc_loss,
                        kl,
                        o["s"].mean(),
                        o["s"].max(),
                        o["valid"].float().mean(),
                        o["eligible"].float().mean(),
                        o["s"].masked_fill(~o["eligible"], 0.0).max(),
                        o["s"].new_tensor(float(o["cost"])),
                        pair,
                        o["sign"].abs().sum(),
                        local,
                        o["rate"],
                        o["turn"],
                    ]
                ).detach()
            )
            m.grpo_update_counter += 1
        return torch.stack(losses).mean(), torch.stack(stats)
