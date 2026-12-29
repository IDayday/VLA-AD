"""One visible device per job. All branches start from A10 and compare equal simulators."""
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from guide38 import GUIDED, sample_with_comfort, steer
import chain28
import feed32
import joint28
import sim32
import train32
from engine34 import cpu_pool, put
from loss32 import update_loss
from loss38 import ARMS, POOLED, REASONS, Weights, choose, terms, conditional_loss
from panels import checkpoint, scores
from physical36 import _step, r28_tail


def trial(seed, arm, tier="private"):
    return Path(os.environ["OUT38"])/tier/"online"/f"s{seed}"/arm


def batches(plan, start, limit):
    held = np.concatenate([scores(panel, "D0", 0)["row"] for panel in ("dev", "extra")]).astype(int)
    logs = np.unique(feed32.design("group"), return_inverse=True)[1].reshape(-1)
    banned = np.isin(logs, logs[held])
    safe = plan.rows[~banned[plan.rows]]
    for step, rows, keys in plan.batches(0, 1, start):
        if step >= limit:
            return
        bad = banned[rows]
        if bad.any():
            rng = np.random.default_rng([plan.seed, step, 38010])
            rows[bad] = rng.choice(safe[~np.isin(safe, rows)], size=bad.sum(), replace=False)
        yield step, rows, keys, int(bad.sum())


@torch.no_grad()
def retry(h, x, z, eps, parents, use_suffix):
    """Pad only mixed independent prefixes to the maximum needed within the microbatch."""
    from sharing import bind, context, expanded
    b = len(z)
    keep = torch.as_tensor(use_suffix, device=z.device)
    m = int((~use_suffix).sum(1).max())
    prefix = parents[:, :, :4].clone()
    ctx = context(h, x)
    if m:
        rows = torch.arange(b, device=z.device)[:, None]
        ix = keep.long().argsort(dim=1)[:, :m]
        noise = eps[rows, ix]
        v = [noise[:, :, 0].reshape(-1, 8, 3)]
        c = expanded(ctx, m)
        with bind(z[rows, ix].reshape(-1)):
            for k in range(3):
                law = _step(h, c, v[-1], k)
                v.append(law.loc + law.scale * noise[:, :, k+1].reshape(-1, 8, 3))
        fresh = torch.stack(v, 1).reshape(b, m, 4, 8, 3)
        prefix[rows, ix] = torch.where(keep[rows, ix][..., None, None, None], prefix[rows, ix], fresh)
    v = [prefix[:, :, 3].reshape(-1, 8, 3)]
    with bind(z.reshape(-1)):
        c = expanded(ctx, 4)
        for k in (3, 4):
            law = _step(h, c, v[-1], k)
            v.append(law.loc + law.scale * eps[:, :, k+1].reshape(-1, 8, 3))
    end = torch.stack(v[1:], 1).reshape(b, 4, 2, 8, 3)
    clip = float(h.final_action_clip_value)
    plans = h.denorm_odo(v[-1].clamp(-clip, clip)).reshape(b, 4, 8, 3)
    return torch.cat([prefix, end], 2), plans, m*b


def submit(pool, rows, plans, guide=False):
    return [pool.submit(sample_with_comfort if guide else sim32.score, (int(i), y)) for i, y in zip(rows, plans.cpu().numpy())]


def receive(p):
    return np.stack([job.result() for job in p.jobs]).astype("f")


def count(y, stats):
    s = y[:, :, 0]
    stats["sum_metrics"] += y[:, :, :8].sum((0, 1), dtype=float)
    stats["zero"] += int((s == 0).sum())
    stats["sum_best"] += float(s.max(1).sum())
    stats["sum_best12"] += float(s[:, :12].max(1).sum())
    stats["new90"] += int(((s[:, :12].max(1) < .9) & (s.max(1) >= .9)).sum())


@torch.no_grad()
def collect(agent, pool, rows, keys, arm, micro, full, tracker, stats):
    from intent_model import route
    h = agent.action_head
    parts = []
    pooled = arm in POOLED
    tic = time.monotonic()
    for i in range(0, len(rows), micro):
        sl = slice(i, i+micro)
        host = {k: v[sl] for k, v in full.items()}
        x = feed32.gpu(host)
        logits = route(agent, x)
        z, eps = joint28.draws(logits, keys[sl], "global")
        top = torch.argsort(logits, dim=-1, descending=True, stable=True)[:, :2]
        if arm != "C0":
            pair = top.repeat_interleave(2, dim=1)
            z = torch.cat([torch.arange(8, device=z.device).expand(micro, 8), pair, pair], 1)
        if pooled:
            chain, plans = chain28.sample(h, x, z, eps[:, :16])
            stats["paid_steps"] += micro * 80
        else:
            tail = r28_tail(h, x, z[:, :12], eps[:, :12, :4])
            chain, plans = tail.rollout(eps[:, :12, 4].reshape(-1, 8, 3),
                                       eps[:, :12, 5].reshape(-1, 8, 3))
            chain, plans = chain.reshape(micro, 12, 6, 8, 3), plans.reshape(micro, 12, 8, 3)
        parts.append(SimpleNamespace(host=host, z=z, chain=chain, keys=keys[sl], rows=rows[sl],
                                     top=top.cpu().numpy(), eps=eps[:, 12:16],
                                     jobs=submit(pool, rows[sl], plans, arm in GUIDED)))
    stats["root_seconds"] += time.monotonic()-tic
    if not pooled:
        for p in parts:
            tic = time.monotonic()
            if arm in GUIDED:
                raw, symptoms = zip(*(job.result() for job in p.jobs))
                p.roots = np.stack(raw).astype("f")
                p.symptom = np.stack(symptoms)
            else:
                p.roots = receive(p)
            stats["wait_seconds"] += time.monotonic()-tic
            tic = time.monotonic()
            p.parent, p.active, p.suffix, p.why = choose(p.roots, p.top, p.keys, arm)
            parents = p.chain[torch.arange(micro, device=p.z.device)[:, None],
                              torch.as_tensor(p.parent, device=p.z.device)]
            x = feed32.gpu(p.host)
            if arm in GUIDED:
                p.eps, p.is_weight, diag = steer(arm,h,x,p.z[:,12:],p.eps,parents,p)
                stats["guide"] += diag
                if p.suffix.any():
                    stats["vjp_slots"] += micro * 4
            tail, plans, prefixes = retry(h, x, p.z[:, 12:], p.eps, parents, p.suffix)
            p.chain = torch.cat([p.chain, tail], 1)
            p.jobs = submit(pool, p.rows, plans)
            stats["paid_steps"] += micro * 68 + 3*prefixes
            stats["tail_seconds"] += time.monotonic()-tic
    tic = time.monotonic()
    for p in parts:
        p.y = receive(p)
        if not pooled:
            p.y = np.concatenate((p.roots, p.y), axis=1)
        count(p.y, stats)
    stats["wait_seconds"] += time.monotonic()-tic
    if not pooled:
        # One scale for the whole 64-scene batch, determined only by older batches.
        stats["sum_scale"] += tracker.scale()
        stack = lambda name: np.concatenate([getattr(p, name) for p in parts])
        active, why, suffix = map(stack, ("active", "why", "suffix"))
        y = stack("y")[:, :, 0]
        parent = y[np.arange(len(y))[:, None], stack("parent")]
        new = y[:, 12:]
        delta = new-parent
        coef = tracker(delta, active, why)
        if arm in GUIDED:
            coef = coef * stack("is_weight")
        if arm == "C12":
            coef = np.where(active, new-.8, 0.)
        for j in range(len(REASONS)):
            for l, mask in enumerate((active & ~suffix, suffix)):
                k = (why == j) & mask
                w = coef[k]
                d = delta[k]
                stats["retries"][j, l] += [
                    k.sum(), parent[k].sum(), new[k].sum(), (d > 0).sum(), (d < 0).sum(),
                    (d >= .10).sum(), (d <= -.10).sum(), (new[k] >= .90).sum(),
                    np.abs(w).sum(), (w*w).sum(), ((parent[k] < .9) & (new[k] >= .9)).sum()]
        for i, p in enumerate(parts):
            p.coef = coef[i*micro:(i+1)*micro]
    return parts


def probe(h, lp, r, mask, suffix, coef):
    block = [v for v in h.model.final_layer.parameters() if v.requires_grad]
    native = torch.cat([r[:, :12]-.8, (r[:, 12:]-.8) * ~mask], 1)
    first = -(native * lp.sum(-1)).mean()/120
    local_lp = torch.where(suffix, lp[:, 12:, 3:].sum(-1), lp[:, 12:].sum(-1))
    second = -(coef * local_lp).mean()/(4*120)
    def vector(loss):
        return torch.cat([v.detach().float().reshape(-1) for v in
                          torch.autograd.grad(loss, block, retain_graph=True, allow_unused=True)
                          if v is not None])
    a, b = vector(first), vector(second)
    return dict(ordinary_sq=a.dot(a).item(), local_sq=b.dot(b).item(), dot=a.dot(b).item(),
                slots=int(mask.sum().item()), n=len(lp))


def update(a, opt, parts, arm, params, step, stats):
    pooled = arm in POOLED
    tic = time.monotonic()
    for sweep in range(2 if pooled else 1):
        opt.zero_grad(set_to_none=True)
        for i, p in enumerate(parts):
            x = feed32.gpu(p.host)
            device = p.z.device
            y = torch.as_tensor(p.y, device=device)
            if pooled:
                law = chain28.terms(a.action_head, x, p.z, p.chain)
                if sweep == 0:
                    p.old = law["logp"].detach()
                loss, _ = update_loss("A", None, None, p.z, law, y,
                                       torch.zeros(len(y), dtype=torch.bool, device=device), p.old)
                kl = law["kl"].mean()
            else:
                lp, kl_steps = terms(a.action_head, x, p.z, p.chain)
                mask = torch.as_tensor(p.active, device=device)
                suffix = torch.as_tensor(p.suffix, device=device)
                coef = torch.as_tensor(p.coef, dtype=lp.dtype, device=device)
                loss, kl = conditional_loss(lp, kl_steps, y[:, :, 0], mask, suffix, coef)
                if i == 0 and (step+1) % 128 == 0 and arm != "C9":
                    stats["probe"].append(dict(step=step+1, **probe(
                        a.action_head, lp, y[:, :, 0], mask, suffix, coef)))
            (loss / len(parts)).backward()
            stats["sum_kl"] += float(kl.detach())/len(parts)
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True, foreach=False))
        stats["sum_grad"] += norm
        stats["clipped"] += int(norm > 1.)
        stats["updates"] += 1
        opt.step()
    stats["update_seconds"] += time.monotonic()-tic


def fresh(tracker):
    return dict(steps=0, updates=0, replaced=0, paid_steps=0, zero=0, sum_grad=0., clipped=0,
                sum_kl=0., sum_metrics=np.zeros(8), sum_best=0., sum_best12=0., new90=0,
                retries=np.zeros((4, 2, 11)), sum_scale=tracker.scale()*0,
                guide=np.zeros(6), vjp_slots=0, probe=[], wall=0., root_seconds=0., wait_seconds=0., tail_seconds=0., update_seconds=0.)


def serial(stats):
    return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in stats.items()}


def run(args):
    arm, epoch, seed = args.arm, args.epoch, args.seed
    # This entry guard also covers queue workers loaded before the scheduling
    # update. It runs before CUDA setup, model loading or optimizer creation.
    from queue38 import seed_ready
    if not seed_ready(seed):
        print("WAIT_FIRST_SEED",seed,arm,epoch,flush=True)
        return 75
    base = trial(seed, arm)
    dest = trial(seed, arm, "public")
    base.mkdir(parents=True, exist_ok=True)
    if torch.cuda.device_count()!=1:
        raise RuntimeError("one visible accelerator per worker")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fast = os.environ.get("R38_FAST_DIT", "1") == "1"
    yield_128 = os.environ.get("R38_YIELD_128", "0") == "1"
    plan = feed32.Plan(seed)
    start = plan.per_epoch * 10
    limit = plan.per_epoch * (10+epoch)
    marker = base/"rolling.pt"
    a = train32.restore_model("A")
    params = [p for p in a.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=.0001, betas=(.9, .95), weight_decay=.0001, foreach=False)
    try:
        saved = torch.load(marker, map_location="cpu", weights_only=True)
        start = saved["step"]
        opt.load_state_dict(saved["opt"])
        tracker = Weights(arm, saved["tracker"])
        records = saved["records"]
    except FileNotFoundError:
        saved = torch.load(checkpoint("A", 10), map_location="cpu", weights_only=True)
        tracker, records = Weights(arm), {}
    missing, extra = a.load_state_dict({k.removeprefix("agent."): v for k, v in saved["state_dict"].items()}, strict=False)
    if extra or any(not k.startswith(("action_head.old_policy.","action_head.behavior_policy.")) for k in missing):
        raise RuntimeError("unexpected actor format")
    del saved
    def publish(ep):
        put(dest/f"train{ep:02}.json.gz", dict(arm=arm, seed=seed, epoch=ep,
            per_epoch=plan.per_epoch, batch_size=64, group_size=16, microbatch=args.microbatch,
            guide_fields=["eligible","live","preferred","sum_is","sum_is2","sum_grad_norm"],
            fast_dit=fast, reasons=REASONS, methods=["I","H"], columns=["n","parent","child","up","down","up10",
                "down10","new90","abs_weight","sq_weight","cross90"], **records[str(ep)]))
    for ep in range(1, min(epoch, start//plan.per_epoch-10)+1):
        if not (dest/f"train{ep:02}.json.gz").exists():
            publish(ep)
    if start >= limit:
        return
    ep = start//plan.per_epoch - 9
    stats = fresh(tracker)
    if str(ep) in records:
        for k, v in records[str(ep)].items():
            stats[k] = np.asarray(v) if isinstance(stats[k], np.ndarray) else v
    with cpu_pool(args.workers) as pool, ThreadPoolExecutor(2) as io, train32.execution_context(a.action_head, {"fast_dit_forward": fast}):
        stream = iter(batches(plan, start, limit))
        current = next(stream)
        future = io.submit(feed32.batch_input, current[1])
        while current is not None:
            tic = time.monotonic()
            step, rows, keys, replaced = current
            full = future.result()
            current = next(stream, None)
            if current is not None:
                future = io.submit(feed32.batch_input, current[1])
            for group in opt.param_groups:
                group["lr"] = joint28.rate(step, plan.steps)
            parts = collect(a, pool, rows, keys, arm, args.microbatch, full, tracker, stats)
            update(a, opt, parts, arm, params, step, stats)
            del parts
            stats["steps"] += 1
            stats["replaced"] += replaced
            stats["wall"] += time.monotonic()-tic
            now = step+1
            last = now % plan.per_epoch == 0
            stop = (Path(os.environ["OUT38"])/"YIELD").exists()
            if last or now % 128 == 0 or stop:
                records[str(ep)] = serial(stats)
                snap = train32.snapshot(a, arm, now, plan)
                snap["epoch"] = ep
                if last:
                    train32.atomic(base/f"epoch{ep:02}.ckpt", snap)
                train32.atomic(marker, dict(**snap, tracker=tracker.state(), opt=opt.state_dict(), records=records))
                del snap
                print(arm, seed, ep, now, flush=True)
                if (stop or yield_128) and not last:
                    return 75
                if last:
                    publish(ep)
                    ep += 1
                    stats = fresh(tracker)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, default=901931)
    parser.add_argument("--epoch", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--microbatch", type=int, choices=(1, 2, 4, 8, 16), default=2)
    raise SystemExit(run(parser.parse_args()))
