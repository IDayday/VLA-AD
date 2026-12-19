from device import *
from design import config, split, masks, out3
from torch import nn
import torch.distributed as dist
from torch.nn.utils import parameters_to_vector


def head(seed):
    torch.manual_seed(seed)
    a = nn.Sequential(
        nn.Linear(23, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 24)
    )
    nn.init.zeros_(a[-1].weight)
    nn.init.zeros_(a[-1].bias)
    return a


def code(t, state):
    obs = torch.cat(
        (state.status_feature.reshape(2, 8), state.his_traj.reshape(2, 12)), 1
    )
    speed = obs[:, 4:6].norm(dim=1, keepdim=True)
    d = (
        torch.diff(t[..., :2], dim=2, prepend=torch.zeros_like(t[:, :, :1, :2]))
        .norm(dim=-1)
        .cumsum(-1)
    )
    c = torch.stack(
        [
            (d[:, :, 3] - 2 * speed) / 3,
            (d[:, :, 7] - 4 * speed) / 6,
            t[:, :, -1, 1] / 3.5,
        ],
        -1,
    )
    return torch.cat([(obs[:, None, :] / 5).expand(-1, 4, -1), c], -1).clamp(-6, 6)


def route(keys):
    return torch.tensor(
        [[int(c == t) for t in ("init", "step4", "shared", "explicit")] for c in keys],
        device=dev,
        dtype=torch.float32,
    ).T.contiguous()[:, :, None, None]


def decode(m, ctx, z, eps, u, routes, stats=False):
    init, four, multi, explicit = routes.unbind(0)
    x = (z + u * init).flatten(0, 1)
    change = [(u * init).square().mean((-1, -2))]
    sat = []
    for j in range(5):
        ts = m.ddim_t[j].expand(len(x)).contiguous()
        add = m.ddim_sqrt_one_minus_alphas[j] * u * explicit

        def hook(mod, args):
            return args[0] + add.flatten(0, 1), args[1]

        handle = m.action_encoder.register_forward_pre_hook(hook)
        try:
            mu, lv = k.call(m, ctx, x, ts, torch.full_like(ts, j), False)
        finally:
            handle.remove()
        sd = (lv * 0.5).exp().clamp_min(m.eval_min_sampling_denoising_std)
        b = m.eval_randn_clip_value
        noise = eps[:, :, j]
        raw = noise + u * (multi + four if j == 3 else multi)
        x = mu + sd * raw.flatten(0, 1).clamp(-b, b)
        if stats:
            sat.append((raw.abs() >= b).float().mean((-1, -2)))
            diff = (raw.clamp(-b, b) - noise.clamp(-b, b)).flatten(0, 1) * sd
            change.append((diff.reshape_as(u) + add).square().mean((-1, -2)))
    p = m.denorm_odo(x.clamp(-1, 1)).reshape(u.shape)
    if stats:
        sat.append((x.reshape_as(u).abs() >= 1).float().mean((-1, -2)))
        return p, torch.stack(change + sat, -1)
    return p


def draws(items, seed):
    return random(items, seed, (1, 8, 3), dev), random(
        items, seed + 100, (1, 5, 8, 3), dev
    )


def train(tag):
    start = time.monotonic()
    out = out3 / tag
    out.mkdir(exist_ok=True, parents=True)
    if (out / "fit.json").exists():
        return
    ids = split()["legacy" if tag == "legacy" else "train"][
        : {"tiny": 8, "mini": 256}.get(tag)
    ]
    rr = rows()
    a = cache()
    n = 8 if tag == "tiny" else 64
    active = min(world, n // 2)
    if rank >= active:
        return
    assert world == active
    m = load()
    dist.init_process_group("gloo")
    keys = config(tag)
    mods = nn.ModuleList([head(s) for c, l, s in keys]).to(dev)
    opt = torch.optim.AdamW(mods.parameters(), lr=0.004, weight_decay=0.001)
    r = route([c for c, _, _ in keys for _ in range(4)])
    mask = masks(a["valid"])
    weights = np.stack(
        [mask[l] / mask[l].sum(1, keepdims=True) for c, l, s in keys], 1
    ).astype("f")
    assert np.allclose(weights.sum(-1), 1)

    def backward(a, b, c, d, z, e, t, u, w):
        with torch.enable_grad():
            v = u.detach().requires_grad_(True)
            p = decode(m, (a, b, c, d), z, e, v, r)
            diff = p - t
            loss = (
                diff[..., :2].square().sum(-1) + 4 * diff[..., 2].square() + 0.01
            ).sqrt().mean(-1) + 0.005 * v.square().mean((-1, -2))
            loss = (loss * w).reshape(2, -1, 4).sum(-1).mean(0)
            return loss.detach(), torch.autograd.grad(loss.sum(), v)[0], p.detach()

    graph = Graph(backward)
    steps = len(ids) // n
    accum = n // world // 2
    perm = np.array(
        [np.random.default_rng(711 + i).permutation(ids)[: steps * n] for i in range(3)]
    )
    seq = perm.reshape(-1, world, accum, 2)[:, rank].reshape(-1, 2).tolist()
    losses = []
    delta = 0.0
    start_at = 0
    resume = out / "rolling.pt"
    if resume.exists():
        snap = torch.load(resume, map_location="cpu", weights_only=False)
        mods.load_state_dict(snap["state"])
        opt.load_state_dict(snap["optimizer"])
        start_at = snap["step"] * accum
        losses = snap["losses"]
    with cf.ThreadPoolExecutor(2) as io, torch.no_grad(), k.simple(m), k.share(m):
        for i, (ii, pair, h, state, ctx) in enumerate(
            batches(m, rr, seq[start_at:], io), start_at
        ):
            z, e = draws(pair, 31 + i // (steps * accum))
            t = torch.as_tensor(a["t"][ii], device=dev)
            feat = code(t, state)
            with torch.enable_grad():
                u = 2 * torch.tanh(
                    torch.cat([f(feat) for f in mods], 1).reshape(2, -1, 8, 3) * 0.5
                )
            args = (
                *ctx,
                z,
                e,
                t.repeat(1, len(keys), 1, 1),
                u.detach(),
                torch.as_tensor(weights[ii].reshape(2, -1), device=dev),
            )
            loss, grad, p = graph(*args)
            if i == start_at:
                ref = backward(*args)
                delta = max(
                    float((x - y).abs().max()) for x, y in zip((loss, grad, p), ref)
                )
                assert delta < 0.001, delta
                assert torch.isfinite(grad).all()
            u.backward(grad)
            if i % accum == 0:
                total = loss
            else:
                total += loss
            if (i + 1) % accum == 0:
                grads = [p.grad for p in mods.parameters()]
                vec = torch.cat([total, parameters_to_vector(grads)]).cpu()
                dist.all_reduce(vec)
                vec /= world * accum
                assert torch.isfinite(vec).all()
                losses.append(vec[: len(keys)].tolist())
                for x, y in zip(
                    grads, vec[len(keys) :].to(dev).split([g.numel() for g in grads])
                ):
                    x.copy_(y.view_as(x))
                for f in mods:
                    torch.nn.utils.clip_grad_norm_(f.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                if len(losses) % 16 == 0 and not rank:
                    temp = out / "pending.pt"
                    torch.save(
                        dict(
                            state=mods.state_dict(),
                            optimizer=opt.state_dict(),
                            step=len(losses),
                            losses=losses,
                        ),
                        temp,
                    )
                    temp.replace(resume)
                    print(tag, len(losses), time.monotonic() - start, flush=True)
    assert len(losses) == steps * 3
    dist.barrier()
    if rank == 0:
        torch.save(mods.state_dict(), out / "frozen.pt")
        info = {}
        for label, sel in mask.items():
            p = sel[perm.flatten()].reshape(-1, 2, 2)
            info[label] = dict(
                unique=sel[np.unique(perm)].reshape(-1, 2, 2).sum((0, 2)),
                exposed=p.sum((0, 2)),
                bad=(p & ~mask["valid"][perm.flatten()].reshape(-1, 2, 2)).sum((0, 2)),
            )
        put(
            out / "fit.json",
            dict(
                keys=keys,
                steps=steps * 3,
                frames=len(ids),
                seen=len(np.unique(perm)),
                exposures=perm.size,
                n=n,
                masks=info,
                loss=losses,
                seconds=time.monotonic() - start,
                graph_delta_rank0=delta,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                head_sha256=sha(out / "frozen.pt"),
            ),
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    train(sys.argv[1])
