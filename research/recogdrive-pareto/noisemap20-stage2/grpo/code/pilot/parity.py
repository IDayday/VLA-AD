"""Numerical agreement against the native launcher objective on the same drawn chains."""
import argparse
import json
import os
import time
from pathlib import Path
from unittest.mock import patch
import torch
from curve import inputs
from intent_grpo import build, mark
from pilot_data import Reader, TOKENS
from grading import objective, terms, loss
from sharing import optimize, sample
from export_bridge import checkpoint
from preflight import replay


def device(x):
    return {k: v.cuda().float() if k != "valid_len" else v.cuda() for k, v in x.items()}


def native(h, x, z, e):
    b, g = e.shape[:2]
    inp = inputs(x)
    if z is not None:
        inp = mark(inp, z)
    a = h._repeat_expert_action_input(inp, g)
    params = (
        x["last_hidden_state"].repeat_interleave(g, 0),
        inp.his_traj.repeat_interleave(g, 0),
        inp.status_feature.repeat_interleave(g, 0),
    )

    def solve(model, noise, ai, args):
        stream = iter(noise[:, :, 1:].flatten(0, 1).transpose(0, 1).unbind(0))
        with torch.no_grad(), patch.object(
            torch, "randn_like", side_effect=lambda t: next(stream).clone()
        ) as f:
            ch, p = model.sample_chain(
                *args,
                init_actions=noise[:, :, 0].reshape(-1, 8, 3).clone(),
                action_input=ai
            )
        assert f.call_count == 5
        return ch, p

    ch, p = solve(h, e, a, params)
    return ch.view(b, g, 6, 8, 3), p.view(b, g, 8, 3), a, params, solve


def baseline(h, x, z, tape, refnoise):
    b, g = tape.shape[:2]
    inp = inputs(x)
    if z is not None:
        inp = mark(inp, z)
    chain, p, a, params, solve = native(h, x, z, tape)
    teacher, _ = solve(
        h.old_policy,
        refnoise,
        inp,
        (x["last_hidden_state"], inp.his_traj, inp.status_feature),
    )
    chains = chain.flatten(0, 1)
    step = h.get_logprobs(*params, chains, action_input=a)
    gamma = (h.gamma_denoising ** (4 - torch.arange(5, device="cuda"))).to(step)
    logp = h._reduce_chain_logprobs(step, b, g, 5, gamma)
    k = h._chain_transition_reference_kl(*params, chains, a, b, g, 5, gamma)
    bc = (
        -h.get_logprobs(
            x["last_hidden_state"],
            inp.his_traj,
            inp.status_feature,
            teacher,
            action_input=inp,
        )
        .clamp(-5, 2)
        .mean((1, 2))
        .view(b, -1)
        .mean()
    )
    return chain, p, teacher.view(b, 1, 6, 8, 3), (logp, k, bc)


def grad(a, l):
    a.zero_grad(set_to_none=True)
    l.backward()
    g = {
        n: p.grad.detach().clone()
        for n, p in a.named_parameters()
        if p.grad is not None
    }
    assert not any("old_policy" in n or "route." in n for n in g)
    return g


def check(args):
    import numpy as np, lzma
    from cache8 import _relative, _passed
    from maneuvers import classify

    t = time.monotonic()
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(623)
    reader = Reader()
    ids = reader.order[:2]
    tok = [str(TOKENS[i]) for i in ids]
    rows = json.loads(
        (Path(os.environ["BANK_ROOT"]) / "meta/train103.json").read_bytes()
    )
    paths = {rows[i]["token"]: replay.metric(rows[i]) for i in ids}
    path, _ = checkpoint(args.arm, 50)
    a, _ = build(path, args.arm, paths)
    a.cuda().train()
    h = a.action_head
    h.old_policy.eval()
    h.set_frozen_modules_to_eval_mode()
    x = device(reader.read(0))
    z = torch.tensor([2, 5], device="cuda") if args.arm == "D0" else None
    e = torch.randn(2, 16, 6, 8, 3, device="cuda")
    u = torch.randn(2, 1, 6, 8, 3, device="cuda")
    print("ready", time.monotonic() - t, torch.__version__, flush=True)
    ch, p, ref, base = baseline(h, x, z, e, u)
    replay.init()
    tab = []
    for tkn, traj in zip(tok, p):
        raw = lzma.decompress(paths[tkn].read_bytes())
        s, w, cache = replay.sim(raw, traj.cpu().numpy(), False)
        ego = cache.ego_state.rear_axle
        actual = classify(_relative(w, [ego.x, ego.y, ego.heading]))
        tab.append(np.column_stack((s, _passed(s), actual)))
    table = torch.from_numpy(np.stack(tab)).float().cuda()
    adv, shaped, gate = objective(h, p, table)
    assert gate.shape == (2, 16)
    baseline_loss = loss(h, base, adv)
    grads = grad(a, baseline_loss[0])
    base = tuple(q.detach() for q in base)
    l0 = torch.stack(baseline_loss).detach()
    del baseline_loss
    torch.cuda.empty_cache()
    doc = {
        "arm": args.arm,
        "peak_native_GiB": torch.cuda.max_memory_allocated() / 2**30,
        "modes": [],
    }
    torch.cuda.reset_peak_memory_stats()
    print("base", l0.tolist(), flush=True)
    for graph in [False, True] if args.graph else [False]:
        with optimize(h, graph) as replayed:
            fast, plans = sample(h, x, z, e)
            teacher, _ = sample(h.old_policy, x, z, u)
            rebuild = terms(h, x, z, ch, ref)
            l = loss(h, rebuild, adv)
            accelerated = grad(a, l[0])
            assert grads.keys() == accelerated.keys()
            rel = float(
                (
                    sum((g - accelerated[k]).square().sum() for k, g in grads.items())
                    / sum(g.square().sum() for g in grads.values())
                ).sqrt()
            )
            result = dict(
                graph=graph,
                mean_abs_logp=float((base[0] - rebuild[0]).abs().mean().detach()),
                chain=float((fast - ch).abs().max()),
                teacher=float((ref - teacher).abs().max()),
                plan=float((plans - p).abs().max()),
                grad_relative_l2=rel,
                params=len(grads),
                loss_terms=(l0 - torch.stack(l).detach()).abs().tolist(),
            )
            print("comparison", result, flush=True)
            assert rel < 0.004 and max(result["loss_terms"]) < 0.001
            torch.testing.assert_close(plans, p, atol=0.001, rtol=1.0e-4)
            assert result["chain"] < 0.001 and result["teacher"] < 0.001
            start = time.monotonic()
            for j in range(6):
                if z is not None:
                    zt = z.flip(0) if j % 2 else z
                else:
                    zt = None
                q, y = sample(h, x, zt, e)
                if j % 2 and z is not None:
                    assert (q - fast).abs().max() > 0.001
                else:
                    torch.testing.assert_close(q, fast)
                anchor, _ = sample(h.old_policy, x, zt, u)
                lt = loss(h, terms(h, x, zt, q, anchor), adv)
                a.zero_grad(set_to_none=True)
                lt[0].backward()
                torch.cuda.synchronize()
                if j == 0:
                    start = time.monotonic()
            result.update(
                seconds_micro=(time.monotonic() - start) / 5,
                replays=sum(w.used for w in replayed),
                peak_shared_GiB=torch.cuda.max_memory_allocated() / 2**30,
            )
            print("speed", result["seconds_micro"], result["replays"], flush=True)
            doc["modes"].append(result)
    args.out.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm", default="D0", choices=("D0", "B"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--graph", action="store_true")
    check(p.parse_args())
