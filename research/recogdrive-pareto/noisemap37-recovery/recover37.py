"""R37 frozen pilot -> simulator diagnosis -> one actor retry per treatment.

All chains are private. A rollout whose parent or direction is not eligible
is absent from the retry tensor, never substituted with a synthetic reward.
"""
import os
from pathlib import Path
import numpy as np

ARMS = ("I", "H", "N", "W", "P05", "P", "P2")
KINDS = ("NC", "DAC", "TTC", "progress", "comfort", "unlocalized")
SEED = 370211


def root():
    return Path(os.environ["OUT37"])


def path(model, row):
    return root() / "private" / model / f"{int(row)}.npz"


def trigger(scores):
    s = np.asarray(scores)
    if s.shape[-1] != 9 or not np.isfinite(s).all():
        raise ValueError("expected R32 scorer output")
    return (s[..., 0] < .90) | (s[..., [1, 2, 4]] < 1.).any(-1)


def cached(f):
    """Two requests, each with the broad pilot followed by four independent I draws."""
    j = list(f["arms"]).index("I")
    top = f["top"].astype(int)
    def stack(first, extra):
        one = f[first][top]
        other = f[extra][j].reshape(2, 4, *one.shape[1:])
        return np.concatenate((one[:, None], other), axis=1).reshape(10, *one.shape[1:])
    z = np.repeat(top, 5)
    return dict(z=z, parent=stack("pilot_scores", "scores"),
                broad_sum=float(f["pilot_scores"][:, 0].sum()),
                plan=stack("pilot_plan", "plans"), chain=stack("pilot_chain", "chain"))


def streams(row):
    """Original slot order determines random draws, even when some slots are skipped."""
    rng = np.random.default_rng([SEED, int(row)])
    iid = rng.standard_normal((10, 6, 8, 3)).astype("f")
    axis = rng.standard_normal((10, 8, 3))
    axis /= np.linalg.norm(axis, axis=(1, 2), keepdims=True)
    return iid, axis.astype("f")


def prepare(row, model, pool):
    from panel36 import private_row
    from feedback37 import feedback
    with np.load(private_row(model, row), allow_pickle=False) as f:
        a = cached(f)
    picks = np.flatnonzero(trigger(a["parent"]))
    a.update(picks=picks, row=int(row))
    work = pool.submit(feedback, row, a["plan"][picks]) if len(picks) else None
    return a, work


def probe(tail, seconds, normal, yaw):
    """Evaluate the plan VJP AT this parent by centering the R36 tail at its v4,v5."""
    import torch
    from physical36 import sensitivity
    from sharing import bind
    from physical36 import _step
    # The unperturbed chain is the pilot. Freeze the exact effective last
    # innovation even in the presence of a small change in batch arithmetic.
    with torch.no_grad(), bind(tail.requests):
        fifth = _step(tail.h, tail.context, tail.v4, 4)
        e5 = (tail.v5 - fifth.loc) / fifth.scale
    def centered(delta, _unused):
        return tail(tail.v4 + tail.sigma * delta, e5)
    p = sensitivity(centered, tail.v4, seconds, normal, yaw)
    # Control for requesting a physical direction at a different instant.
    wrong = torch.where(seconds <= 2., seconds + 2., seconds - 2.)
    w = sensitivity(centered, tail.v4, wrong, normal, yaw)
    return e5, p, w


class ReplayTail:
    """Re-use the exact realized preclip states. v4 is in latent, not noise units."""
    def __init__(self, h, x, z, chains):
        import torch
        from physical36 import _step
        from sharing import bind, expanded, context
        self.h, self.requests, self.frames = h, z, chains
        self.context = expanded(context(h, x), len(z))
        with bind(z):
            fourth = _step(h, self.context, chains[:, 3], 3)
        self.mu, self.sigma = fourth.loc.detach(), fourth.scale.detach()
        self.v4, self.v5 = chains[:, 4], chains[:, 5]
        if h.training or len(h.ddim_t) != 5 or chains.shape != (len(z), 6, 8, 3):
            raise ValueError("need five R28 transitions in eval mode")
        if not torch.isfinite(chains).all().item():
            raise FloatingPointError("nonfinite chain")

    def decode(self, v4, e5):
        import torch
        from physical36 import _step
        from sharing import bind
        with bind(self.requests):
            fifth = _step(self.h, self.context, v4, 4)
            v5 = fifth.loc + fifth.scale * e5
        clip = float(self.h.final_action_clip_value)
        plan = self.h.denorm_odo(v5.clamp(-clip, clip)).reshape(-1, 8, 3)
        if not (torch.isfinite(v5).all() & torch.isfinite(plan).all()).item():
            raise FloatingPointError("nonfinite model output")
        return torch.cat((self.frames[:, :4], v4[:, None], v5[:, None]), 1), plan

    def __call__(self, v4, e5):
        return self.decode(v4, e5)[1]


def generate(agent, a, f):
    """I and H for every trigger. Other arms only on a common, localized subset."""
    import torch
    from feed32 import sample_input
    from physical36 import r28_tail
    x = sample_input(a["row"])
    h = agent.action_head
    device = x["last_hidden_state"].device
    def tensor(v, dtype=torch.float32):
        return torch.as_tensor(v, device=device, dtype=dtype)
    def cpu(v):
        return v.detach().cpu().numpy()
    pick = a["picks"]
    iid, rnd = streams(a["row"])
    z = tensor(a["z"][pick], torch.long)
    c = tensor(a["chain"][pick])
    noise = tensor(iid[pick])
    arms, idx, paths, plans = [], [], [], []
    def append(arm, indices, result):
        if not len(indices):
            return
        arms.extend([ARMS.index(arm)]*len(indices))
        idx.extend(indices)
        paths.append(cpu(result[0]))
        plans.append(cpu(result[1]))
    with torch.no_grad():
        ind = r28_tail(h, x, z[None], noise[None, :, :4])
        append("I", pick, ind.rollout(noise[:, 4], noise[:, 5]))
        tail = ReplayTail(h, x, z, c)
        append("H", pick, tail.decode(tail.mu + tail.sigma*noise[:, 4], noise[:, 5]))
        known = np.flatnonzero(f["valid"])
        gain = np.zeros(len(pick))
        usable = np.zeros(len(pick), bool)
        weak_time = np.zeros(len(pick), bool)
        residual = np.zeros(len(pick))
        cosine = np.zeros(len(pick))
        if len(known):
            rr = tensor(known, torch.long)
            sub = ReplayTail(h, x, z[rr], c[rr])
            last, p, w = probe(sub, tensor(f["time"][known]), tensor(f["normal"][known]), float(f["yaw"]))
            gain[known] = cpu(p.gain)
            usable[known] = cpu(p.valid)
            weak_time[known] = ~cpu(w.valid)
            cosine[known] = cpu((w.direction*p.direction).sum((1, 2)))
            residual[known] = cpu((p.nominal - tensor(a["plan"][pick[known]])).abs().flatten(1).amax(1))
            keep = cpu(p.valid)
            slots = pick[known]
            for arm, step in (("N", tensor(rnd[slots])), ("W", w.direction),
                              ("P05", p.direction*.5), ("P", p.direction), ("P2", p.direction*2)):
                if not keep.any():
                    break
                # A zero-gradient W is missing and consumes no score.
                use = keep & cpu(w.valid) if arm == "W" else keep
                if not use.any():
                    continue
                decoded = sub.decode(sub.v4 + sub.sigma*step, last)
                append(arm, slots[use], tuple(t[tensor(use, torch.bool)] for t in decoded))
    return dict(slot=np.array(idx, int), arm=np.array(arms, int), child=np.concatenate(plans),
                child_chain=np.concatenate(paths), gain=gain, usable=usable, weak_time=weak_time,
                replay_error=residual, time_cosine=cosine)


def respond(agent, item, pool):
    from feedback37 import rescore
    a, work = item
    if work is None:
        return a, None
    f = work.result()
    out = generate(agent, a, f)
    a.update(out, **f)
    return a, pool.submit(rescore, a["row"], a["child"])


def finish(item, model):
    from engine34 import save_array
    from io32 import retry_io
    a, work = item
    if work is not None:
        a["result"], a["after"] = work.result()
    retry_io(lambda: save_array(path(model, a["row"]), **a))


def run(model, part, shard, workers):
    import torch
    import train32
    from panel36 import read, task_rows
    from runner36 import load_agent
    from engine34 import cpu_pool
    rows = task_rows(read(), part, shard)[0]
    pending = [int(r) for r in rows if not path(model, r).exists()]
    if not pending:
        return 0
    if torch.cuda.device_count() != 1:
        raise RuntimeError("one visible GPU per worker")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    agent = load_agent(model)
    with cpu_pool(workers) as pool, train32.execution_context(agent.action_head, {}):
        for i in range(0, len(pending), workers):
            if (root() / "YIELD").exists():
                return 75
            batch = [prepare(r, model, pool) for r in pending[i:i+workers]]
            leaves = [respond(agent, job, pool) for job in batch]
            for job in leaves:
                finish(job, model)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(run(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])))
