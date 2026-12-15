"""Stage 3 C0 through C3. Same 16-trajectory budget and V1 scoring path in all arms."""

from core import *

METRIC_NAMES = ["loss", "policy_loss", "bc_loss", "reference_kl_loss", "base_reward"]
from pdms_policy import comparisons
from feedback_grpo import tracked_local
from track import Capture
import numpy as np


class Tracked(Capture):
    def simulate_proposals(self, states, initial_ego_state):
        result = super().simulate_proposals(states, initial_ego_state)
        if len(result) == 17:
            self.groups.append(tracked_local(result))
        return result


def configure(m, arm, choice, reward):
    assert arm in ["C0", "C1", "C2", "C3"]
    feedback = arm in ["C2", "C3"]
    mixture = arm in ["C1", "C3"]
    assert reward["metrics"]["source"] == "AI"
    ens = np.asarray(reward["ensemble"])
    m.normalize_advantage_batch = True
    assert not m.use_gspo_ratio and m.use_core_pareto_grpo
    attach_scorer(m)
    m.simulator = Tracked(m.simulator.proposal_sampling)
    m.simulator.groups = []
    sampler = m.sample_chain
    reverse = m.p_mean_variance
    orig = m._compute_core_pareto_advantages
    m.in_rollout = False

    def sample(self, h, his, status, **kw):
        assert len(h) % 16 == 0
        self.in_rollout = True
        self.simulator.groups.clear()
        try:
            self.reverse_i = 0
            ans = sampler(h, his, status, **kw)
            assert self.reverse_i == 5
            return ans
        finally:
            self.in_rollout = False
            self.min_sampling_denoising_std = 0.04

    def mixed(self, *args, **kw):
        if self.in_rollout:
            if mixture and self.reverse_i == 4:
                # Change the last-step standard deviation floor, beforehand, without editing actions.
                h = args[0]
                scales = h.new_full((len(h) // 16, 16), float(choice["low"]))
                scales[:, -int(choice["wide"]) :] = 0.04
                self.min_sampling_denoising_std = scales.reshape(-1, 1, 1)
            self.reverse_i += 1
        return reverse(*args, **kw)

    def advantages(self, rewards, c, traj, ref, tokens):
        adv, gw, aux = orig(rewards, c, traj, ref, tokens)
        b = len(tokens)
        assert len(self.simulator.groups) == b, (b, len(self.simulator.groups))
        a = adv.detach().reshape(b, 16).cpu().numpy().astype(np.float64)
        scores = (
            torch.stack([c[k].reshape(b, 16) for k in KEYS], dim=2)
            .detach()
            .cpu()
            .numpy()
        )

        def mask(k):
            return (
                aux["core_pareto_" + k + "_mask"]
                .reshape(b, 16)
                .cpu()
                .numpy()
                .astype(bool)
            )

        valid = mask("valid")
        prog = valid & mask("ep_floor_ok")
        front = prog & mask("pareto_front")
        ok = prog & (scores[:, :, 4] == 1) & (scores[:, :, 6] == 1)
        new = a.copy()
        if feedback:
            for i in range(b):
                new[i] = comparisons(
                    self.simulator.groups[i], scores[i], ok[i], front[i], a[i], ens
                )
        shift = new - a
        assert abs(shift.sum(1)).max() < 1.0e-5 and (shift[~front] < 1.0e-6).all()
        self.stats = [
            valid.mean(),
            prog.mean(),
            front.mean(),
            scores[:, :, 0].max(1).mean(),
            scores[:, :, 0].std(1).mean(),
            float((abs(shift) > 1.0e-7).mean()),
            float(abs(shift).mean()),
            float((shift * scores[:, :, 0]).sum(1).mean()),
        ]
        self.first_scores = scores[:, :, 0].tolist()
        return adv.new_tensor(new).reshape_as(adv), gw, aux

    m.p_mean_variance = types.MethodType(mixed, m)
    m.sample_chain = types.MethodType(sample, m)
    m._compute_core_pareto_advantages = types.MethodType(advantages, m)


class Objective103(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.planner = m

    def forward(self, h, a, t, bc):
        ans = self.planner.forward_grpo(h, a, t, sample_time=16, bc_coeff=bc)
        vals = torch.stack([ans[k].detach() for k in METRIC_NAMES[:5]])
        return ans["loss"], torch.cat([vals, vals.new_tensor(self.planner.stats)])
