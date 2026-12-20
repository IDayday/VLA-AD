"""End-to-end, training-only checks on a disposable copy. No checkpoint is updated."""
import argparse
import contextlib
import hashlib
import json
import lzma
import math
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.distributions import Normal
from curve import read, inputs
from intent_model import create, request
from intent_grpo import Base, build, choose, fixed_agent_forward, mark

P1, P = (Path(os.environ[k]) for k in ("P1", "P"))
sys.path[:0] = [
    str(P / d)
    for d in ["noisemap19-intent-learning", "code/noisemap19", "code/b14", "code"]
]
import replay
from cache8 import _relative, _passed
from maneuvers import classify


def training_pair():
    nav = Path(os.environ["NAV8"])
    ds = P1 / "design"
    group, split = [np.load(ds / (k + ".npy")) for k in ["group", "split"]]
    candidates = np.random.default_rng(827).permutation(np.flatnonzero(split == 0))
    idx = candidates[[0, np.flatnonzero(group[candidates] != group[candidates[0]])[0]]]
    assert not set(group[idx]) & set(group[split == 1])
    tok = np.load(nav / "tokens.npy")[idx].tolist()
    rows = json.loads(
        (Path(os.environ["BANK_ROOT"]) / "meta/train103.json").read_bytes()
    )
    paths = {r["token"]: replay.metric(r) for r in [rows[i] for i in idx]}
    assert all(paths[t].is_file() for t in tok)
    parts = [read(i, t) for i, t in zip(idx, tok)]
    x = {k: torch.cat([p[k] for p in parts], 0) for k in parts[0]}
    y = {"trajectory": torch.from_numpy(np.load(ds / "gt.npy")[idx]).float().cuda()}
    assert x["last_hidden_state"].shape == (2, 2800, 1536) and y[
        "trajectory"
    ].shape == (2, 8, 3)
    return x, y, tok, paths


def assert_same(a, b, atol=3e-5):
    assert a.shape == b.shape
    torch.testing.assert_close(a, b, atol=atol, rtol=3e-5)
    return float((a - b).abs().max())


def fingerprint(a):
    sha = hashlib.sha256()
    for n, p in a.named_parameters():
        if not p.requires_grad:
            assert p.grad is None
            sha.update(n.encode())
            sha.update(p.detach().cpu().contiguous().numpy().tobytes())
    return sha.hexdigest()


def rollout(h, v, hist, status, ai, key):
    steps = []
    noise = []
    original = h.p_mean_variance
    sample = torch.randn_like

    def recorder(*args, **kw):
        result = original(*args, **kw)
        steps.append(tuple(u.detach().clone() for u in result[:2]))
        return result

    def rand(*args, **kw):
        e = sample(*args, **kw)
        noise.append(e.clone())
        return e

    torch.manual_seed(key)
    with patch.object(h, "p_mean_variance", recorder), patch.object(
        torch, "randn_like", rand
    ):
        chain, plan = h.sample_chain(v, hist, status, action_input=ai)
    assert len(steps) == len(noise) == 5
    loc, sigma = (torch.stack(seq, 1) for seq in zip(*steps))
    raw = (0.5 * sigma).exp().expand_as(loc)
    eps = torch.stack(noise, 1)
    std = raw.clamp(min=h.min_sampling_denoising_std)
    trial = loc + std * eps.clamp(-5, 5)
    final = trial.detach().clone()
    final[:, -1].clamp_(-1.0, 1.0)
    err = assert_same(chain[:, 1:], final)
    return chain, plan, loc, raw, eps, trial, err


def discount(h):
    return torch.as_tensor(
        [h.gamma_denoising**j for j in range(4, -1, -1)], device="cuda"
    )


def kl(h, batch, chain, chunk):
    v, hist, status, ai = batch
    before = h.reference_kl_chunk_size
    h.reference_kl_chunk_size = chunk
    try:
        return h._chain_transition_reference_kl(
            v, hist, status, chain, ai, 2, 16, 5, discount(h)
        )
    finally:
        h.reference_kl_chunk_size = before


@torch.no_grad()
def pre(a, arm, ck, x, z, behavior):
    h = a.action_head
    ai = inputs(x)
    c = z is not None
    deploy = choose(a, x)
    sft = create(arm, "stage2")
    sd = torch.load(ck, weights_only=False, map_location="cpu")["state_dict"]
    sft.load_state_dict(
        {n.removeprefix("agent."): w for n, w in sd.items()}, strict=True
    )
    sft.cuda().eval()
    if c:
        assert torch.equal(deploy, choose(sft, x))
    torch.manual_seed(310)
    with request(deploy) if c else contextlib.nullcontext():
        ref = sft.action_head.get_action(x["last_hidden_state"], ai).pred_traj
    torch.manual_seed(310)
    out = fixed_agent_forward(a, dict(x), None, None, deploy).pred_traj
    report = {"sft_deploy_linf": assert_same(ref, out)}
    del sft, sd
    vr = x["last_hidden_state"].repeat_interleave(16, 0)
    if c:
        assert Base._repeat_expert_action_input(h, ai, 16) is None
        try:
            h.get_action(x["last_hidden_state"], ai)
        except ValueError:
            pass
        else:
            raise AssertionError("silent missing request")
        ai = mark(ai, z)
    ar = h._repeat_expert_action_input(ai, 16)
    hist, status = [
        f.repeat_interleave(16, 0) for f in [ai.his_traj, ai.status_feature]
    ]
    batch = (vr, hist, status, ar)
    chain, plan, mean, raw, eps, trial, err = rollout(h, *batch, 811)
    assert chain.shape == (32, 6, 8, 3)
    target = chain[:, 1:].flatten(0, 1)
    report["sample_rebuild_linf"] = err
    report["step_transition_linf"] = []
    report["copy_chain_linf"] = []
    report["copy_logp_linf"] = []
    report["clip_noise_fraction"] = float((eps.abs() > 5).float().mean())
    report["clip_final_fraction"] = float((trial[:, -1].abs() > 1).float().mean())
    report["raw_std"] = [[float(v.min()), float(v.max())] for v in raw.unbind(1)]
    report["std_mismatch_fraction"] = float(
        (raw.clamp(min=0.04) != raw.clamp(min=0.1)).float().mean()
    )
    p = h._chain_transition_distribution(vr, hist, status, chain, action_input=ar)
    mu = p.loc.view_as(mean)
    report["step_transition_linf"] = [
        assert_same(u, v, 2e-4) for u, v in zip(mu.unbind(1), mean.unbind(1))
    ]
    assert_same(p.scale.view_as(mean), raw.clamp(min=0.1))
    logp = h.get_logprobs(vr, hist, status, chain, action_input=ar)
    report["normal_replay_linf"] = assert_same(logp, p.log_prob(target))
    other = Normal(p.loc, raw.clamp(min=0.04).flatten(0, 1)).log_prob(target)
    report["unclipped_normal_mean_abs_gap"] = float((other - logp).abs().mean())
    reduced = h._reduce_chain_logprobs(logp, 2, 16, 5, discount(h))
    for obj in [h.old_policy] + ([h.behavior_policy] if behavior else []):
        refchain, refplan, *_ = rollout(obj, *batch, 811)
        report["copy_chain_linf"].append(assert_same(refchain, chain))
        assert_same(refplan, plan)
        old = obj.get_logprobs(vr, hist, status, chain, action_input=ar)
        report["copy_logp_linf"].append(assert_same(logp, old))
        ratio = (reduced - obj._reduce_chain_logprobs(old, 2, 16, 5, discount(h))).exp()
        assert_same(ratio, torch.ones_like(ratio))
    report["reference_kl_before"] = [float(kl(h, batch, chain, j)) for j in (0, 7)]
    assert max(map(abs, report["reference_kl_before"])) < 1e-7
    if c:
        wrong = mark(ar, z.repeat(16))
        q = h._chain_transition_distribution(
            vr, hist, status, chain, action_input=wrong
        )
        report["wrong_order_linf"] = float((p.loc - q.loc).abs().max())
        assert report["wrong_order_linf"] > 1e-5
        for j in [0, 16]:

            def one(k):
                sl = slice(k, k + 1)
                one_ai = h._slice_action_input_batch(ar, k, k + 1)
                return h._chain_transition_distribution(
                    vr[sl], hist[sl], status[sl], chain[sl], action_input=one_ai
                )

            assert_same(one(j).loc, mu[j], 2e-4)
    return report, batch, chain


def assess(traj, paths, tok, rew, gate, z, components):
    replay.init()
    scored = []
    acts = []
    for j, t in enumerate(tok):
        raw = lzma.decompress(paths[t].read_bytes())
        p = traj[j * 16 : (j + 1) * 16].detach().cpu().numpy()
        m, w, cache = replay.sim(raw, p, False)
        ego = cache.ego_state.rear_axle
        acts += list(classify(_relative(w, [ego.x, ego.y, ego.heading])))
        scored.append(m)
    m = np.concatenate(scored)
    f = _passed(m)
    gate = gate.detach().cpu().numpy().astype(bool)
    same = np.asarray(acts) == np.repeat(z.cpu().numpy(), 16) if z is not None else None
    terms = [
        "no_at_fault_collisions",
        "drivable_area_compliance",
        "ego_progress",
        "time_to_collision_within_bound",
        "history_comfort",
        "driving_direction_compliance",
    ]
    delta = {
        n: float(np.max(np.abs(m[:, j] - components[n].detach().cpu().numpy())))
        for j, n in enumerate(terms, 1)
    }

    def reweight(w):
        return m[:, 1] * m[:, 2] * (w * m[:, 3] + 5 * m[:, 4] + 2 * m[:, 5]) / (w + 7.0)

    np.testing.assert_allclose(m[:, 0], reweight(5), atol=1e-6)
    np.testing.assert_allclose(rew.cpu().numpy(), reweight(10), atol=1e-6)
    np.testing.assert_array_equal(gate, (m[:, 1] >= 1) & (m[:, 2] >= 1))
    assert max(delta.values()) < 1e-5, delta

    def raw(x):
        order = x.reshape(2, 16)
        return np.argmax(order, 1)

    shaped = np.where(gate, reweight(10) + 0.05 * m[:, 3], -0.5 + 0.05 * reweight(10))
    return dict(
        component_max_abs=delta,
        v1_recomputed_linf=float(np.max(np.abs(m[:, 0] - reweight(5)))),
        native_recomputed_linf=float(np.max(np.abs(rew.cpu().numpy() - reweight(10)))),
        native_gate_misses={
            terms[k - 1]: int(np.sum(gate & (m[:, k] < 0.999999))) for k in [4, 5, 6]
        },
        proxy_best_switches=int(np.sum(raw(shaped) != raw(m[:, 0]))),
        native_reward_mean=float(rew.mean()),
        v1_PDMS=float(m[:, 0].mean()),
        native_vs_v1_max_abs=float(
            np.max(np.abs(m[:, 0] - rew.detach().cpu().numpy()))
        ),
        native_safe=int(gate.sum()),
        F=int(f.sum()),
        native_safe_not_F=int((gate & ~f).sum()),
        F_not_native_safe=int((f & ~gate).sum()),
        matched=int(same.sum()) if same is not None else None,
        passed_match=int((f & same).sum()) if same is not None else None,
    )


def update(a, x, y, tok, paths, z, batch, chains, behavior):
    h = a.action_head
    a.train()
    h.old_policy.eval()
    frozen = fingerprint(a)
    assert not h.old_policy.training
    if z is not None:
        assert not h.route.training
    required = []
    hooks = []
    if z is not None:
        for name, model in [("learner", h), ("teacher", h.old_policy)] + (
            [("behavior", h.behavior_policy)] if behavior else []
        ):

            def check(mod, args, n=name):
                received = args[0]
                shape = len(received)
                expected = z.repeat_interleave(shape // len(z))
                assert shape in (2, 10, 32, 160) and torch.equal(received, expected), (
                    n,
                    shape,
                )
                required.append((n, shape))

            hooks.append(
                model.model.timestep_encoder.intent.register_forward_pre_hook(check)
            )
    data = {
        "runtime": {
            k: getattr(h, k)
            for k in (
                "hard_gate_nc",
                "hard_gate_dac",
                "hard_gate_ttc",
                "hard_gate_ddc",
                "hard_gate_tlc",
                "use_trajectory_level_objective",
                "trajectory_logprob_reduce",
                "use_gspo_ratio",
                "use_safety_shaped_reward",
                "use_diversity_reward",
                "progress_bonus_weight",
                "unsafe_reward_floor",
                "unsafe_pdms_scale",
                "advantage_mode",
                "reward_mode",
                "safety_advantage_mode",
            )
        }
    }
    scorer = h.reward_fn

    def score(p, t, *args, **kwargs):
        r, m = scorer(p, t, *args, **kwargs)
        assert list(t) == [q for q in tok for _ in range(16)]
        data.update(assess(p, paths, tok, r, h._compute_hard_safety_mask(m), z, m))
        return r, m

    optim = torch.optim.AdamW(
        [p for p in a.parameters() if p.requires_grad], lr=1e-6, weight_decay=0.0
    )
    torch.manual_seed(119)
    with patch.object(h, "reward_fn", score):
        result = fixed_agent_forward(a, dict(x), y, tok, z)
        print("native forward", data, flush=True)
        result.loss.backward()
    for hk in hooks:
        hk.remove()
    if z is not None:
        sampler = "behavior" if behavior else "learner"
        assert (
            required.count((sampler, 32)) == 5 and required.count(("teacher", 2)) == 5
        )
        assert (
            ("learner", 10) in required
            and ("learner", 160) in required
            and ("teacher", 160) in required
        )
        g = h.model.timestep_encoder.intent.weight.grad
        assert g is not None and torch.count_nonzero(g[z].norm(dim=-1)) == 2
        data["conditional_grad_norm"] = float(g.norm())
    data["intent_trace"] = {
        n + "_" + str(b): required.count((n, b)) for n, b in sorted(set(required))
    }
    for k in [
        "loss",
        "base_reward",
        "policy_loss",
        "bc_loss",
        "bc_coeff",
        "reference_kl_loss",
        "reference_kl_coeff",
        "grpo_advantage_std_after",
        "grpo_advantage_zero_ratio",
    ]:
        if k in result:
            data[k] = float(result[k].detach())
            assert math.isfinite(data[k])
    torch.testing.assert_close(
        result.loss,
        result.policy_loss
        + result.bc_coeff * result.bc_loss
        + result.reference_kl_coeff * result.reference_kl_loss,
    )
    grad = torch.nn.utils.clip_grad_norm_(
        [p for p in a.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True
    )
    data["planner_grad_norm"] = float(grad)
    assert grad > 0
    optim.step()
    a.eval()
    assert frozen == fingerprint(a)
    data["frozen_unchanged"] = True
    with torch.no_grad():
        k0, k7 = [kl(h, batch, chains, j) for j in (0, 7)]
        assert 0 < float(k0) < 100 and abs(float(k0 - k7)) < 1e-7 + 1e-3 * float(k0)
        data["reference_kl_after"] = [float(k0), float(k7)]
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["D0", "B", "A"], default="D0")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--behavior", action="store_true")
    args = parser.parse_args()
    assert not args.out.exists()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(811)
    x, y, tok, paths = training_pair()
    z = torch.tensor([0, 3], device="cuda") if args.arm == "D0" else None
    a, applied = build(args.ckpt, args.arm, paths, args.behavior)
    a.cuda().eval()
    before, batch, chain = pre(a, args.arm, args.ckpt, x, z, args.behavior)
    print("check", before, flush=True)
    after = update(a, x, y, tok, paths, z, batch, chain, args.behavior)
    print("post", after, flush=True)
    doc = dict(
        arm=args.arm,
        behavior=args.behavior,
        training_pair=2,
        G=16,
        K=5,
        one_discarded_step_lr=1e-6,
        stage2_sha256=hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
        launcher_defaults=applied,
        comparison=before,
        step=after,
        peak_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
    )
    args.out.write_text(
        json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
