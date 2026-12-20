"""Frozen C2 five-step DDIM control. No old-policy or reference weights enter SFT."""

import argparse
from pathlib import Path
import json
import os
import numpy as np
import torch
from unittest.mock import patch
from torch.distributions import Normal
from curve import read, inputs
from export_bridge import checkpoint, file_sha
from intent_grpo import build
from preflight import assert_same, discount


def frozen(actor):
    src = torch.load(actor, map_location="cpu", weights_only=True)
    assert src["global_step"] == 15000 and len(src["state_dict"]) == 347
    sd = {k.removeprefix("agent.action_head."): v for k, v in src["state_dict"].items()}
    assert all(k.startswith("agent.action_head.") for k in src["state_dict"])
    a, _ = build(checkpoint("B", 50)[0], "B", {})
    h = a.action_head
    for m in (h, h.old_policy):
        missing, other = m.load_state_dict(sd, strict=False)
        assert not other and all(
            k.startswith("old_policy.") or ".cot_" in k for k in missing
        ), (other, missing[:3])
        assert all(torch.equal(m.state_dict()[k], v) for k, v in sd.items())
        # Inactive modules from later versions are explicitly zeroed in both copies.
        for name, u in m.state_dict().items():
            if ".cot_" in name and not name.startswith("old_policy."):
                u.zero_()
    h.requires_grad_(False).eval().cuda()
    assert h.config.sampling_method == "ddim" and not h.config.use_last_vla
    assert h.min_sampling_denoising_std == 0.04 and h.min_logprob_denoising_std == 0.1
    assert (
        h.eval_min_sampling_denoising_std == 0.0001
        and h.randn_clip_value == 5
        and h.eval_randn_clip_value == 1
    )
    assert h.final_action_clip_value == 1 and not hasattr(h, "route")
    return h, len([k for k in h.old_policy.state_dict() if ".cot_" in k])


def draw(h, x, tape, deploy):
    n = len(tape)
    data = {k: v.expand(n, *v.shape[1:]) for k, v in x.items()}
    a = inputs(data)
    v = data["last_hidden_state"]
    args = (v, a.his_traj, a.status_feature)
    raw = tape[:, 1:].unbind(1)
    capture = []
    native = h.p_mean_variance

    def call(*args, **kw):
        assert kw.get("cot_condition_tokens") is None
        loc, var, m = native(*args, **kw)
        capture.append((args[0].clone(), loc.clone(), var.clone()))
        return loc, var, m

    stream = iter(raw)
    with (
        patch.object(h, "p_mean_variance", call),
        patch.object(
            torch, "randn_like", side_effect=lambda q: next(stream).clone()
        ) as gen,
    ):
        if deploy:
            result = h.get_action(v, a, init_actions=tape[:, 0].clone())
            plan = result.pred_traj
        else:
            chain, plan = h.sample_chain(
                *args, init_actions=tape[:, 0].clone(), action_input=a
            )
        assert gen.call_count == len(capture) == 5
    prev, mu, logvar = (torch.stack(seq, 1) for seq in zip(*capture))
    raw_sd = (logvar * 0.5).exp().expand_as(mu)
    sd = raw_sd.clamp_min(0.0001 if deploy else 0.04)
    low = 1 if deploy else 5
    preclip = mu + sd * tape[:, 1:].clamp(-low, low)
    final = preclip.detach().clone()
    final[:, -1].clamp_(-1, 1)
    base = torch.cat([tape[:, :1], final], 1)
    err = max(
        assert_same(prev, base[:, :-1]), assert_same(h.denorm_odo(base[:, -1]), plan)
    )
    out = dict(means=mu, raw_sd=raw_sd, preclip=preclip, chain=base, plans=plan)
    check = dict(rebuild=err)
    if not deploy:
        check["original"] = assert_same(chain, base)
        target = chain[:, 1:].flatten(0, 1)
        probs = []
        for m in (h, h.old_policy):
            law = m._chain_transition_distribution(*args, chain, action_input=a)
            check["means"] = assert_same(law.loc, mu.flatten(0, 1), 2e-4)
            check["std"] = assert_same(law.scale, raw_sd.clamp_min(0.1).flatten(0, 1))
            lp = m.get_logprobs(*args, chain, action_input=a)
            check["proxy_formula"] = assert_same(lp, law.log_prob(target))
            probs.append(lp)
        check["proxy_copy"] = assert_same(*probs)
        lp = probs[0]
        agg = [h._reduce_chain_logprobs(p, 1, n, 5, discount(h)) for p in probs]
        check["ratio"] = assert_same((agg[0] - agg[1]).exp(), torch.ones_like(agg[0]))
        out.update(
            proxy=lp.view_as(mu),
            step_score=agg[0],
            sample_normal=Normal(mu, sd).log_prob(preclip),
        )
    return {k: v.detach().cpu().numpy() for k, v in out.items()}, check


@torch.inference_mode()
def run(actor, root, n):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    folder = root / "weak"
    folder.mkdir(exist_ok=True)
    h, dropped = frozen(actor)
    d = Path(os.environ["P1"]) / "design"
    split = np.load(d / "split.npy")
    group = np.load(d / "group.npy")
    rows = np.random.default_rng(758013).permutation(np.flatnonzero(split == 0))[:n]
    assert not set(group[rows]) & set(group[split == 1])
    tokens = np.load(Path(os.environ["NAV8"]) / "tokens.npy")
    checks = {}
    records = []
    for j, i in enumerate(rows):
        x = read(i, str(tokens[i]))
        noise = torch.as_tensor(
            np.random.default_rng([590128, j]).standard_normal(
                (16, 6, 8, 3), dtype=np.float32
            ),
            device="cuda",
        )
        item = {"raw": noise.cpu().numpy()}
        for name, deploy in [("learn", False), ("deploy", True)]:
            out, c = draw(h, x, noise, deploy)
            item.update({name + "_" + k: v for k, v in out.items()})
            for k, u in c.items():
                checks[name + "_" + k] = max(checks.get(name + "_" + k, 0), u)
        records.append(item)
    tape = {k: np.stack([it[k] for it in records]) for k in records[0]}
    archive = folder / f"trace-{n}.npz"
    with archive.with_suffix(".tmp").open("wb") as f:
        np.savez(f, **tape)
    archive.with_suffix(".tmp").replace(archive)
    raw = tape["raw"][:, :, 1:]
    summary = {}
    axis = (0, 1, 3, 4)
    for k, sd, clip in [("learn", 0.04, 5), ("deploy", 0.0001, 1)]:
        scale = tape[k + "_raw_sd"]
        summary[k] = dict(
            innovation_clipped=(np.abs(raw) > clip).mean(axis).tolist(),
            floor_rate=(scale < sd).mean(axis).tolist(),
            mean_scale=scale.mean(axis).tolist(),
            noise_floor=sd,
            innovation_clip=clip,
            action_clip=float((np.abs(tape[k + "_preclip"][:, :, -1]) > 1).mean()),
        )
    lp = tape["learn_proxy"]
    pre = tape["learn_sample_normal"]
    formula = (
        lp.clip(-5, 2).mean((-2, -1)) * np.array([0.6**j for j in range(4, -1, -1)])
    ).sum(-1) / sum(0.6**j for j in range(5))
    np.testing.assert_allclose(formula, tape["learn_step_score"], rtol=1e-5, atol=1e-5)
    summary.update(
        weights=file_sha(actor),
        global_step=15000,
        frames=n,
        group=16,
        keys=347,
        inactive_zero=dropped,
        times=h.ddim_t.tolist(),
        proxy_floor=0.1,
        replay=checks,
        hash=file_sha(archive),
        normal_gap=np.abs(pre - lp).mean(axis).tolist(),
        proxy_clipped=((lp < -5) | (lp > 2)).mean(axis).tolist(),
    )
    (folder / f"report-{n}.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print("validated", n, checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("actor", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--n", type=int, default=64)
    a = p.parse_args()
    run(a.actor, a.root, a.n)
