"""E4: matched 3-seed control adapters on a frozen C2. Log-disjoint within this pilot."""

from pathlib import Path
import sys, os, math, json, time, multiprocessing as mp, concurrent.futures as cf, contextlib
from run import k, Graph, random, cohort, replay, D, torch, np, patch
from torch import nn
import torch.distributed as dist
from torch.nn.utils import parameters_to_vector

rank = int(os.environ["LOCAL_RANK"])
slot, phase, out = sys.argv[1:4]
dev = "cuda:" + str(rank)
dest = D / out / slot
seeds = [191, 192, 193]


def head(seed):
    torch.manual_seed(seed)
    a = nn.Sequential(
        nn.Linear(23, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 24)
    )
    nn.init.zeros_(a[-1].weight)
    nn.init.zeros_(a[-1].bias)
    return a


def code(t, obs):
    # Continuous supervision from target arc length at 2/4 s and lateral endpoint.
    speed = obs[:, 4:6].norm(dim=1, keepdim=True)
    d = (
        torch.diff(t[..., :2], dim=2, prepend=torch.zeros_like(t[:, :, :1, :2]))
        .norm(dim=-1)
        .cumsum(-1)
    )
    c = torch.stack(
        [
            (d[:, :, 3] - 2 * speed) / 3.0,
            (d[:, :, 7] - 4 * speed) / 6.0,
            t[:, :, -1, 1] / 3.5,
        ],
        -1,
    )
    return torch.cat([(obs[:, None, :] / 5).expand(-1, 4, -1), c], -1).clamp(-6, 6)


def decode(m, ctx, z, eps, u):
    # Channel A shifts z0 only. B feeds u to the action encoder with timestep-dependent scale.
    x = (z + u if slot == "A" else z).flatten(0, 1)
    for j in range(5):
        ts = m.ddim_t[j].expand(len(x)).contiguous()
        idx = torch.full_like(ts, j)

        def hook(mod, args):
            return (
                args[0] + m.ddim_sqrt_one_minus_alphas[j] * u.flatten(0, 1),
                args[1],
            )

        handle = (
            m.action_encoder.register_forward_pre_hook(hook) if slot == "B" else None
        )
        try:
            mu, lv = k.call(m, ctx, x, ts, idx, False)
        finally:
            if handle:
                handle.remove()
        sd = (
            (lv * 0.5)
            .exp()
            .clamp_min(getattr(m, "eval_min_sampling_denoising_std", 0.0001))
        )
        b = getattr(m, "eval_randn_clip_value", 1.0)
        x = mu + sd * eps[:, :, j].flatten(0, 1).clamp(-b, b)
    return m.denorm_odo(x.clamp(-1, 1)).reshape(z.shape)


def run():
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = cohort("paired")
    logs, g = np.unique([r["log"].rsplit("_", 2)[0] for r in rows], return_inverse=True)
    test = np.flatnonzero(g % 4 == 0)
    train = np.random.default_rng(619).permutation(np.flatnonzero(g % 4 != 0))[:1536]
    assert len(test) == 485 and len(train) == 1536 and not set(g[test]) & set(g[train])
    with (
        cf.ProcessPoolExecutor(
            max_workers=4, mp_context=mp.get_context("fork"), initializer=replay.init
        ) as pool,
        cf.ThreadPoolExecutor(2) as io,
    ):
        pool.submit(os.getpid).result()
        torch.cuda.set_device(rank)
        dist.init_process_group("gloo")
        assert dist.get_world_size() == 16
        model = k.create("public", dev).eval().requires_grad_(False)
        Graph.mod = model.model
        heads = nn.ModuleList([head(seed) for seed in seeds]).to(dev)
        opt = torch.optim.AdamW(heads.parameters(), lr=0.004, weight_decay=0.001)

        def f(a, b, c, d, z, e, t, u):
            with torch.enable_grad():
                v = u.detach().requires_grad_(True)
                p = decode(model, (a, b, c, d), z, e, v)
                diff = p - t
                loss = (
                    (
                        diff[..., :2].square().sum(-1)
                        + 4 * diff[..., 2].square()
                        + 0.01
                    ).sqrt()
                ).mean(-1)
                loss = loss + 0.005 * v.square().mean((-1, -2))
                grad = torch.autograd.grad(loss.sum() / 8, v)[0]
                return loss.detach(), grad, p.detach()

        graph = Graph(f)

        def fetch(ids):
            items = [rows[i] for i in ids]
            h, a, t = k.batch(items, "cpu")
            return items, h, a

        def batches(seq):
            q = [io.submit(fetch, ids) for ids in seq[:4]]
            for j, ids in enumerate(seq):
                items, h, a = q.pop(0).result()
                if j + 4 < len(seq):
                    q.append(io.submit(fetch, seq[j + 4]))
                obs = k.BatchFeature(
                    data=dict(
                        his_traj=a.his_traj.to(dev),
                        status_feature=a.status_feature.to(dev),
                    )
                )
                vec = torch.cat(
                    (obs.status_feature.reshape(2, 8), obs.his_traj.reshape(2, 12)), 1
                )
                t = torch.tensor(
                    [r["target"] for r in items], device=dev, dtype=torch.float32
                )
                ctx = k.context(model, h.to(dev), obs)
                yield ids, items, ctx, t, code(t, vec)

        def predict(batch, seed, learn):
            ids, items, ctx, t, feat = batch
            z = random(items, seed, (1, 8, 3), dev).repeat(1, 12, 1, 1)
            e = random(items, seed + 100, (1, 5, 8, 3), dev).repeat(1, 12, 1, 1, 1)
            u = torch.cat([v(feat) for v in heads], 1).reshape_as(z)
            u = 2 * torch.tanh(u * 0.5)
            args = (*ctx, z, e, t.repeat(1, 3, 1, 1), u.detach())
            loss, grad, p = graph(*args)
            if learn and seed == 31:
                if not hasattr(predict, "seen"):
                    ref = f(*args)
                    err = [
                        float((x - y).abs().max()) for x, y in zip((loss, grad, p), ref)
                    ]
                    assert max(err) < 0.001, err
                    print("check", rank, err, flush=True)
                    predict.seen = 1
            if learn:
                u.backward(grad)
            return loss, p, u.detach(), z, e

        with k.simple(model), k.share(model):
            seq = []
            for epoch in range(3):
                perm = np.random.default_rng(711 + epoch).permutation(train)
                seq.extend(perm.reshape(24, 16, 2, 2)[:, rank].reshape(-1, 2))
            opt.zero_grad(set_to_none=True)
            for i, batch in enumerate(batches(seq)):
                loss, *_ = predict(batch, 31 + i // 48, True)
                if i % 2:
                    grads = [p.grad for p in heads.parameters()]
                    vector = parameters_to_vector(grads).cpu()
                    dist.all_reduce(vector)
                    vector = vector.to(dev) / 32
                    for a, b in zip(grads, vector.split([p.numel() for p in grads])):
                        a.copy_(b.view_as(a))
                    for h in heads:
                        torch.nn.utils.clip_grad_norm_(h.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    if rank == 0 and (i == 1 or (i + 1) % 16 == 0):
                        print(
                            "step",
                            (i + 1) // 2,
                            float(loss.mean()),
                            time.monotonic() - start,
                            flush=True,
                        )
            if not rank:
                torch.save(
                    dict(
                        state=heads.state_dict(),
                        train=train.tolist(),
                        test=test.tolist(),
                        seeds=seeds,
                    ),
                    dest / "heads.pt",
                )
            seq = test[rank::16].tolist()
            todo = []
            done = []

            def pop():
                idx, token, p, u, j = todo.pop(0)
                result = j.result(timeout=180)
                result.update(idx=idx, token=token, p=p, u=u)
                done.append(result)

            with torch.no_grad():
                for j, batch in enumerate(
                    batches(
                        [
                            seq[i : i + 2] if i + 1 < len(seq) else [seq[i]] * 2
                            for i in range(0, len(seq), 2)
                        ]
                    )
                ):
                    ids, items, ctx, t, feat = batch
                    groups = []
                    codes = []
                    for seed in (51, 52, 53, 54):
                        _, p, u, z, e = predict(batch, seed, False)
                        base = decode(
                            model, ctx, z[:, :1], e[:, :1], torch.zeros_like(z[:, :1])
                        )
                        groups.append(torch.cat((base, p), 1))
                        codes.append(u)
                    p = torch.cat(groups, 1).cpu().numpy()
                    u = torch.stack(codes, 1).cpu().numpy()
                    for n, idx in enumerate(ids):
                        if n == 1 and ids[1] == ids[0]:
                            continue
                        todo.append(
                            (
                                idx,
                                items[n]["token"],
                                p[n],
                                u[n],
                                pool.submit(replay.run, items[n], p[n]),
                            )
                        )
                    while len(todo) > 4:
                        pop()
                while todo:
                    pop()
            assert len(done) == len(seq)
            # No score used in training or checkpoint selection.
            np.savez(
                dest / f"{rank:02d}.npz",
                **{f: np.stack([x[f] for x in done]) for f in done[0]},
            )
        dist.barrier()
        dist.destroy_process_group()
        print("complete", rank, len(done), time.monotonic() - start, flush=True)


if __name__ == "__main__":
    run()
