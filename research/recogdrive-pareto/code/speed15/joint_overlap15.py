"""Overlap the same seven PDM calls with rollout and backpropagation of other scenes in this update."""

from pathlib import Path
import sys, time, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from unittest.mock import patch

W = Path(__file__).resolve().parent
sys.path.insert(0, str(W.parent / "whole15"))
from model import *
from time import perf_counter as clock


def init_cpu(cfg):
    global scorer
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    scorer = c.ReCogDriveDiffusionPlanner.__new__(c.ReCogDriveDiffusionPlanner)
    nn.Module.__init__(scorer)
    scorer.metric_cache_loader = None
    scorer._init_stage3_oracle(cfg)
    c.attach_scorer(scorer)


def cpu_scores(row, packed):
    start = clock()
    token = row["token"]
    cache = {token: load_cache(row)}
    cached = clock()
    gt, il, first, anc, reflected, fresh, grid1, grid2 = torch.from_numpy(packed).split(
        (1, 1, 8, 4, 4, 4, 8, 8)
    )

    def score(q):
        v, b = scorer.reward_fn(q, [token] * len(q), cache, return_components=True)
        b["pdms"] = v
        return b

    gt0, il0, c0, c1 = [score(q) for q in (gt, il, first, anc)]
    ok = passes(torch.stack([c1[k] for k in KEYS], 1))
    # Only score four siblings. Use the corrected anchor's pass flag just as in model.sample.
    proposal = score(torch.where(ok[:, None, None], reflected, fresh))
    y1, y2 = score(grid1), score(grid2)
    parts = (gt0, il0, c0, c1, proposal, y1, y2)
    names = tuple(gt0)
    out = torch.cat([torch.stack([t[k] for k in names], 1) for t in parts], 0)
    assert out.shape[0] == 34 and not torch.cuda.is_initialized()
    return token, names, out.numpy(), cached - start, clock() - cached


def cpu_feat(row):
    start = clock()
    h, a, t = batch([row], "cpu")
    return h, a, t, clock() - start


@torch.no_grad()
def rollout(m, head, row, seed, dev, feat, executor):
    h, a, t, io = feat
    h = h.to(dev)
    a = BatchFeature(data={k: v.to(dev) for k, v in a.items()})
    assert t == [row["token"]]
    torch.manual_seed(seed)
    m.old_policy.eval()
    _, il = m.old_policy.sample_chain(
        h,
        a.his_traj,
        a.status_feature,
        deterministic=bool(m.core_pareto_reference_sample_deterministic),
        action_input=a,
        allow_target_tokens=False,
    )
    z = torch.randn(6, 1, 16, 8, 3, device=dev)
    cap = []
    hook = m.action_decoder.register_forward_pre_hook(
        lambda _, args: cap.append(args[0].detach())
    )
    try:
        ch, p, mu, std, cost = branch(m, context(m, h, a), z[:, :, :12])
    finally:
        hook.remove()
    assert len(cap) == 5 and cost == 60
    latent = cap[-1].mean(1)
    adj, idx = head.correct(p, a, latent)

    def sibling(e):
        other = (mu[8:] + std[8:] * e.clamp(-5, 5)).clamp(-1, 1)
        proposal, _ = head.correct(m.denorm_odo(other), a, latent[8:])
        return other, proposal

    r, pr = sibling(reflect(m, mu[8:], std[8:], z[5, 0, 8:12]))
    fresh, pf = sibling(z[5, 0, 12:])
    torch.manual_seed(seed + 8000000)
    anchor, hidden = native(m, h, a)
    cand = shift(anchor.expand(16, -1, -1), head.grid)
    packed = torch.cat([a.action, il, adj, pr, pf, cand]).detach().cpu().numpy()
    assert packed.shape == (38, 8, 3)
    future = executor.submit(cpu_scores, row, packed)
    x = attributes(anchor, a.status_feature, a.his_traj, hidden)
    return (
        dict(
            h=h,
            a=a,
            t=t,
            ch=ch,
            p=p,
            n=12,
            cost=60,
            x=x,
            rate=(idx != 0).float().mean(),
            anchor=anchor,
        ),
        future,
        il,
        r,
        fresh,
        io,
        metric(row),
    )


@torch.no_grad()
def prepare(m, head, part, stats):
    o, future, il, r, fresh, io, cachepath = part
    ts = clock()
    token, keys, values, read_time, cpu_time = future.result(timeout=180)
    stats["wait"] += clock() - ts
    stats["cpu"] += cpu_time
    stats["cache"] += read_time
    stats["feat"] += io
    assert token == o["t"][0]
    m.metric_cache_loader.metric_cache_paths = {token: cachepath}
    block = torch.from_numpy(values).to(r.device)
    gt, refIL, base, alt, y = block.split((1, 1, 12, 4, 16))

    def fields(a):
        return {k: v for k, v in zip(keys, a.unbind(1))}

    def asmat(a):
        return a[:, [keys.index(k) for k in KEYS]]

    refs = iter([fields(gt), fields(refIL)])

    def cached(*args, **kw):
        v = next(refs)
        return v["pdms"], v

    with (
        patch.object(m.old_policy, "sample_chain", return_value=(None, il)),
        patch.object(m, "reward_fn", cached),
    ):
        ref = m._compute_core_pareto_reference_components(o["h"], o["a"], o["t"], {})
    assert next(refs, None) is None
    b = fields(base)
    valid, eligible = eligibility(m, b, ref)
    anchors = asmat(base[8:])
    ok = passes(anchors)
    other = torch.where(ok[:, None, None], r, fresh)
    sign = recovery(anchors, asmat(alt), ref["ref_ep"].reshape(-1)[0])
    sign *= ((other.abs() < 0.999999) & (o["ch"][8:, -1].abs() < 0.999999)).all((1, 2))
    y = asmat(y)[None]
    u = target(y, o["anchor"], o["a"].status_feature, head.grid)
    assert u.shape == (1, 16) and torch.isfinite(u).all()
    o.update(
        ref=ref,
        s=b["pdms"],
        c=b,
        valid=valid,
        eligible=eligible,
        sign=sign,
        other=other,
        r=u,
        turn=ok.float().mean(),
        score_table=y,
    )
    return o


class Pipeline:
    def __init__(self, m, head, dev):
        self.m, self.head, self.dev = m, head, dev
        self.score = ProcessPoolExecutor(
            1,
            mp_context=mp.get_context("spawn"),
            initializer=init_cpu,
            initargs=(m.config.grpo_cfg,),
        )
        self.io = ThreadPoolExecutor(2)

    def close(self):
        self.io.shutdown(wait=True)
        self.score.shutdown(wait=True)

    def iterate(self, requests):
        assert len(requests) == 4
        futures = [self.io.submit(cpu_feat, row) for row, _ in requests]
        self.stats = {
            k: 0.0 for k in ("feat", "cache", "cpu", "wait", "gen", "io_wait", "prep")
        }
        parts = []
        for (row, seed), future in zip(requests, futures):
            t = clock()
            feat = future.result(timeout=90)
            self.stats["io_wait"] += clock() - t
            t = clock()
            parts.append(
                rollout(self.m, self.head, row, seed, self.dev, feat, self.score)
            )
            self.stats["gen"] += clock() - t
        for part in parts:
            t = clock()
            o = prepare(self.m, self.head, part, self.stats)
            self.stats["prep"] += clock() - t
            yield o
