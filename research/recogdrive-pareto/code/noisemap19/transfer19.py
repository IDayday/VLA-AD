"""Paired frozen actors. One process per PPU, two input threads and four CPU scorers per rank."""

from pathlib import Path
import os, sys, json, hashlib, time, multiprocessing as mp, concurrent.futures as cf

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D))
import kernel as k
from kernel import torch, np
import replay
from replay15 import transformer_only
from unittest.mock import patch


def read(name):
    return json.loads((D / (name + ".json")).read_bytes())


def cohort(name):
    buf = (D / (name + ".json")).read_bytes()
    assert hashlib.sha256(buf).hexdigest() == read("cohort")[name + "_sha256"]
    return json.loads(buf)


def data():
    p = cohort("paired")
    b = {r["idx"] for r in p}
    return p + [r for r in cohort("random") if r["idx"] not in b]


def random(rows, seed, dims, dev):
    return torch.from_numpy(
        np.stack(
            [
                np.random.default_rng(1000000 * seed + r["idx"]).standard_normal(
                    dims, dtype=np.float32
                )
                for r in rows
            ]
        )
    ).to(dev)


def gen(m, ctx, z, e=None):
    x = z.flatten(0, 1)
    for j in range(5):
        ts = m.ddim_t[j].expand(len(x)).contiguous()
        idx = torch.full_like(ts, j)
        x, lv = k.call(m, ctx, x, ts, idx, e is None)
        if e is not None:
            sd = (
                (0.5 * lv)
                .exp()
                .clamp_min(getattr(m, "eval_min_sampling_denoising_std", 0.0001))
            )
            bound = getattr(m, "eval_randn_clip_value", 1.0)
            x = x + sd * e[:, :, j].flatten(0, 1).clamp(-bound, bound)
    return m.denorm_odo(x.clamp(-1, 1)).reshape(z.shape)


class Graph:
    def __init__(self, f):
        self.f = f
        self.g = None
        self.disabled = False

    def __call__(self, *args):
        if self.disabled:
            return self.f(*args)
        if self.g is None:
            ref = self.f(*args)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self.args = [a.detach().contiguous().clone() for a in args]
                for _ in range(2):
                    self.f(*self.args)
                self.g = torch.cuda.CUDAGraph()
                with (
                    patch.object(
                        self.mod, "forward", transformer_only.__get__(self.mod)
                    ),
                    torch.cuda.graph(self.g, stream=stream),
                ):
                    self.out = self.f(*self.args)
            torch.cuda.current_stream().wait_stream(stream)
            self.g.replay()
            delta = max((x - y).abs().max().item() for x, y in zip(self.out, ref))
            print("graph check", delta, flush=True)
            if delta > 1.0e-6:
                self.disabled = True
                return ref
        for v, x in zip(self.args, args):
            v.copy_(x)
        self.g.replay()
        return tuple(x.clone() for x in self.out)


class Probe:
    def __init__(self, m, dev):
        self.m = m
        self.dev = dev

        def f(a, b, c, d, z, e):
            ctx = (a, b, c, d)
            p = gen(m, ctx, z)
            zz = torch.cat((z[:, :16], z[:, :16], z[:, 16:32]), 1)
            eps = torch.cat((e[:, :16], e[:, 16:], e[:, :16]), 1)
            return (torch.cat((p, gen(m, ctx, zz, eps)), 1),)

        self.f = Graph(f)

    @torch.no_grad()
    def __call__(self, rows, h, a, first):
        z = random(rows, 19, (64, 8, 3), self.dev)
        e = random(rows, 20, (32, 5, 8, 3), self.dev)
        ctx = k.context(self.m, h, a)
        with k.share(self.m):
            (p,) = self.f(*ctx, z, e)
        if first:
            ref = self.m.sample_chain(
                h,
                a.his_traj,
                a.status_feature,
                init_actions=z[:, 0],
                deterministic=True,
            )[1]
            err = (ref - p[:, 0]).abs().max().item()
            print("deterministic parity", err, flush=True)
            assert err < 0.001
            # Match native get_action with the same 5 suffix draws on-device.
            obs = k.BatchFeature(
                data=dict(his_traj=a.his_traj, status_feature=a.status_feature)
            )
            torch.cuda.manual_seed(13)
            eps = torch.stack([torch.randn_like(z[:, 0]) for _ in range(5)], 1)
            torch.cuda.manual_seed(13)
            out = self.m.get_action(h, obs, init_actions=z[:, 0], deterministic=False)[
                "pred_traj"
            ]
            with k.share(self.m):
                test = gen(self.m, ctx, z[:, :1], eps[:, None])[:, 0]
            err = (test - out).abs().max().item()
            print("native parity", err, flush=True)
            assert err < 0.001
        return dict(p=p.cpu().numpy(), z=z.cpu().numpy())


def process(slot, phase, out, limit, rank, world):
    st = time.monotonic()
    if phase == "base":
        rs = data()
    else:
        rs = cohort("paired")
    selected = rs[:limit][rank::world]
    jobs = [selected[i : i + 2] for i in range(0, len(selected), 2)]
    assert jobs
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with (
        cf.ProcessPoolExecutor(
            max_workers=4, mp_context=mp.get_context("fork"), initializer=replay.init
        ) as pool,
        cf.ThreadPoolExecutor(2) as io,
    ):
        assert not torch.cuda.is_initialized()
        pool.submit(os.getpid).result()
        torch.cuda.set_device(rank)
        dev = "cuda:" + str(rank)
        model = (
            (k.c.make_model([], dev) if slot == "A" else k.create("public", dev))
            .eval()
            .requires_grad_(False)
        )
        assert model.config.sampling_method == "ddim" and model.ddim_t.tolist() == [
            80,
            60,
            40,
            20,
            0,
        ]
        if phase == "base":
            op = Probe(model, dev)
        else:
            from suffix19 import Transfer as Inverse

            op = Inverse(model, dev, gen, Graph, random)
        print(
            "start",
            slot,
            rank,
            phase,
            len(selected),
            round(time.monotonic() - st, 2),
            flush=True,
        )
        todo = []
        done = []
        wait = 0.0
        doubled = lambda rows: rows if len(rows) == 2 else rows * 2

        def load(i):
            return io.submit(k.batch, doubled(jobs[i]), "cpu")

        pending = {i: load(i) for i in range(min(3, len(jobs)))}

        def pop():
            nonlocal wait
            r, rec, job = todo.pop(0)
            t = time.monotonic()
            rec.update(job.result(timeout=300))
            wait += time.monotonic() - t
            rec.update(idx=r["idx"], token=r["token"])
            done.append(rec)

        Graph.mod = model.model
        with k.simple(model):
            for i, rr in enumerate(jobs):
                h, a, tok = pending.pop(i).result()
                if i + 3 < len(jobs):
                    pending[i + 3] = load(i + 3)
                assert tok == [r["token"] for r in doubled(rr)]
                obs = k.BatchFeature(
                    data=dict(
                        his_traj=a.his_traj.to(dev),
                        status_feature=a.status_feature.to(dev),
                    )
                )
                pack = op(doubled(rr), h.to(dev), obs, i == 0)
                for l, r in enumerate(rr):
                    rec = {x: y[l] for x, y in pack.items()}
                    p = rec["p"]
                    assert np.isfinite(p).all() and p.shape[1:] == (8, 3)
                    if phase == "base" and "target" in r:
                        p = np.concatenate((p, np.asarray(r["target"], "f")))
                    todo.append((r, rec, pool.submit(replay.run, r, p)))
                while len(todo) > 4:
                    pop()
                if i == 0 or (i + 1) % 8 == 0:
                    print(
                        "progress",
                        slot,
                        rank,
                        i + 1,
                        len(jobs),
                        round(time.monotonic() - st, 2),
                        round(wait, 2),
                        flush=True,
                    )
                if i == 0:
                    while todo:
                        pop()
                    print("pilot OK", rank, done[0]["scalar_error"], flush=True)
        while todo:
            pop()
        for rec in done:
            if phase == "base" and len(rec["score"]) == 112:
                for name in ("score", "xy", "lane"):
                    v = rec[name]
                    rec[name] = np.concatenate(
                        (v, np.full((4, *v.shape[1:]), -9, v.dtype))
                    )
        final = {name: np.stack([r[name] for r in done]) for name in done[0]}
        path = D / out / slot / f"{rank:02d}.npz"
        tmp = path.with_suffix(".tmp")
        with tmp.open("xb") as f:
            np.savez(f, **final)
        tmp.replace(path)
        print(
            "saved",
            slot,
            rank,
            len(done),
            round(time.monotonic() - st, 2),
            round(wait, 2),
            torch.cuda.max_memory_reserved() // 2**20,
            flush=True,
        )


if __name__ == "__main__":
    slot, phase, out, limit = sys.argv[1:]
    process(
        slot,
        phase,
        out,
        int(limit),
        int(os.environ["LOCAL_RANK"]),
        int(os.environ["WORLD_SIZE"]),
    )
