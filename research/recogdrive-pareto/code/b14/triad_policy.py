"""Five paired ablations. Train via native Pareto-GRPO, with equal weights for scenes of unequal size."""

from core import *
from triad_kernel import context, branch
from unittest.mock import patch

ARMS = {
    "D0": (False, False, False),
    "D1": (True, False, False),
    "D2": (False, True, False),
    "D3": (False, False, True),
    "D4": (True, True, True),
}


def setup(m):
    assert (
        m.use_core_pareto_grpo and not m.use_gspo_ratio and m.core_pareto_use_ep_floor
    )
    assert (
        m.core_pareto_require_nc
        and m.core_pareto_require_dac
        and m.core_pareto_use_ddc_guard
    )
    assert m.min_sampling_denoising_std == 0.04 and not m.config.use_expert_features
    attach_scorer(m)
    m.normalize_advantage_batch = True
    m.set_frozen_modules_to_eval_mode()
    m.old_policy.eval()


def eligibility(m, c, r):
    ddc = c[KEYS[6]]
    guard = (ddc >= m.core_pareto_ddc_min_absolute) | (
        ddc >= r["ref_ddc"] - m.core_pareto_ddc_drop_tolerance
    )
    valid = guard & (c[KEYS[1]] >= 1) & (c[KEYS[2]] >= 1)
    return valid, valid & (c[KEYS[3]] >= r["ref_ep"] - m.core_pareto_ep_floor_tolerance)


@torch.no_grad()
def prepare(m, rows, dev, arm, seed, small=False):
    adaptive, guide, tree = ARMS[arm]
    assert len(rows) == 4 and len(set(r["token"] for r in rows)) == 4
    buf = []
    for i, r in enumerate(rows):
        h, a, t = batch([r], dev)
        if small:
            h = h[:, :12]
        torch.manual_seed(seed + i * 16)
        noise = torch.randn(6, 1, 24, 8, 3, device=dev)
        cache = {t[0]: load_cache(r)}
        ref = m._compute_core_pareto_reference_components(h, a, t, cache)
        ctx = context(m, h, a)
        buf.append(
            dict(
                ctx=ctx,
                noise=noise,
                h=h,
                a=a,
                t=t,
                cache=cache,
                ref=ref,
                cost=0,
                blocks=[],
            )
        )

    def draw(o, k, n):
        # Two batches of 8 support direct pilot matching to D0, including the same final noise.
        roots = n // 2 if tree else n
        ch, p, _, _, cost = branch(
            m,
            o["ctx"],
            o["noise"][:, :, k : k + n],
            roots,
            3,
            "signed" if guide else None,
        )
        s, c = m.reward_fn(p, o["t"] * n, o["cache"], return_components=True)
        c = {key: v for key, v in c.items() if torch.is_tensor(v) and v.numel() == n}
        c["pdms"] = s
        valid, eligible = eligibility(m, c, o["ref"])
        o["blocks"].append((ch, p, s, c, valid, eligible))
        o["cost"] += cost
        ranking = eligible & (
            c[KEYS[6]] >= 0.95
        )  # Strict common DDC only for allocation, native Pareto masks for the loss.
        return float(s.masked_fill(~ranking, -1.0).max() + 1.0e-5 * s.max())

    priority = [draw(o, 0, 8) for o in buf]
    hard = set(np.argsort(priority, kind="stable")[:2].tolist())
    for i, o in enumerate(buf):
        if not adaptive or i in hard:
            draw(o, 8, 8)
            if adaptive:
                draw(o, 16, 8)
        ch, p, s, c, v, e = zip(*o.pop("blocks"))
        o.update(
            ch=torch.cat(ch),
            p=torch.cat(p),
            s=torch.cat(s),
            c={k: torch.cat([q[k] for q in c]) for k in c[0]},
            valid=torch.cat(v),
            eligible=torch.cat(e),
            priority=priority[i],
            n=sum(map(len, s)),
        )
        for k in ["cache", "noise", "ctx"]:
            del o[k]
        assert len(o["ch"]) == o["n"] and all(k in o["c"] for k in KEYS)
    assert sum(o["n"] for o in buf) == 64 and sum(o["cost"] for o in buf) == (
        192 if tree else 320
    )
    return buf


class ReplayObjective(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.planner = m

    def forward(self, o, bc):
        m = self.planner
        g = o["n"]

        def chain(h, *args, **kw):
            assert len(h) == g
            return o["ch"], o["p"]

        def reward(plan, tokens, *args, **kw):
            assert (
                tokens == o["t"] * g and plan is o["p"] and kw.get("return_components")
            )
            return o["s"], o["c"]

        old = m._compute_core_pareto_advantages

        def verify(*args, **kw):
            adv, w, aux = old(*args, **kw)
            valid = aux["core_pareto_valid_mask"].flatten().bool()
            ep = aux["core_pareto_ep_floor_ok_mask"].flatten().bool()
            assert torch.equal(o["valid"], valid) and torch.equal(
                o["eligible"], valid & ep
            )
            return adv, w, aux

        # Scope to one on-policy call. BC and reference KL retain their original distributions.
        with (
            patch.object(m, "sample_chain", chain),
            patch.object(m, "reward_fn", reward),
            patch.object(
                m,
                "_compute_core_pareto_reference_components",
                lambda *args, **kw: o["ref"],
            ),
            patch.object(m, "_compute_core_pareto_advantages", verify),
        ):
            res = m.forward_grpo(o["h"], o["a"], o["t"], sample_time=g, bc_coeff=bc)
        logging = torch.stack(
            [
                res[k].detach()
                for k in ["loss", "policy_loss", "bc_loss", "reference_kl_loss"]
            ]
            + [
                o["s"].mean(),
                o["s"].max(),
                o["valid"].float().mean(),
                o["eligible"].float().mean(),
                o["s"].masked_fill(~o["eligible"], 0.0).max(),
                o["s"].new_tensor(float(o["cost"])),
            ]
        )
        return res["loss"], logging
