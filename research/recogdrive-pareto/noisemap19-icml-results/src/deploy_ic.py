"""Frozen score directions. Evaluate each draw separately. No outcome selection."""

from cross_ic import *
from fit_ic import types, unit
from mechanisms import tilt_sample


def sigma(v, rho):
    # adjust log-standard-deviation direction to equal KL against raw unit Gaussian
    lo = np.zeros_like(v[..., :1])
    hi = lo + 3
    for _ in range(24):
        t = (lo + hi) / 2
        z = v * t
        kl = 0.5 * (np.expm1(2 * z) - 2 * z).sum(-1, keepdims=True)
        lo = np.where(kl < rho, t, lo)
        hi = np.where(kl >= rho, t, hi)
    return np.exp(v * hi)


def key(t):
    return t.replace(".", "p")


class Deployment:
    def __init__(self, m, data, out, tag):
        self.m = m
        self.out = out
        self.tag = tag
        self.weights = {
            **dict(np.load(X / "weights.npz")),
            **dict(np.load(X / "others.npz")),
        }
        self.graph = Graph(
            lambda a, b, c, d, z: (gen(m, (a, b, c, d), z[:, :, 0], z[:, :, 1:]),)
        )
        self.det = Graph(lambda a, b, c, d, z: (gen(m, (a, b, c, d), z),))

    def __call__(self, ids, pair, h, state, ctx, first):
        m = self.m
        cal = self.tag in ("cal", "reference")
        reps = 16 if self.tag == "reference" else 4
        obs = (
            torch.cat(
                (state.status_feature.reshape(2, 8), state.his_traj.reshape(2, 12)), 1
            )
            .cpu()
            .numpy()
        )
        key0 = 35500 if self.tag == "reference" else (35100 if cal else 35300)
        w = random(pair, key0, (reps, 6, 8, 3), dev)
        with k.share(m):
            base, mu, sd, _ = trace(m, ctx, w)
        # Only pre-injection means are accessible. The perturbed continuation is recomputed.
        x = w.cpu().numpy().reshape(2, reps, 6, 24)
        mu = mu.cpu().numpy()
        sd = sd.cpu().numpy()
        place = random(pair, key0 + 1, (reps, 6, 24), dev).cpu().numpy()
        uniform = np.stack(
            [
                np.random.default_rng(key0 * 1000000 + r["idx"] + 400000).random(
                    (reps, 6)
                )
                for r in pair
            ]
        )
        static = np.zeros_like(mu[:, :, 0])

        def direct(k, h):
            wt = self.weights[k]
            v = wt[0] + obs[:, None] @ wt[1:21] + h @ wt[21:]
            return unit(v)

        trials = []
        names = []
        energy = []
        sat = []
        deltas = []

        def add(name, r, j, vec=None):
            names.append(name)
            mod = x.copy()
            b = x[:, :, j]
            if isinstance(r, str) and r == "tilt":
                mod[:, :, j] = tilt_sample(b, vec, 0.5, uniform[:, :, j])
            elif isinstance(r, str) and r == "equal":
                den = 0.826 * sd[:, :, j - 1, 0] if j else np.ones((2, reps))
                mod[:, :, j] = b + vec * (0.01 / den)[..., None]
            elif isinstance(r, str) and r == "all":
                mod = x + vec * np.sqrt(0.1 / 6)
            elif vec is not None:
                mod[:, :, j] = (
                    sigma(vec, r) * b
                    if "variance" in name
                    else b + np.sqrt(2 * r) * vec
                )
            v = mod[:, :, j]
            change = mod[:, :, 0] - x[:, :, 0]
            en = (change**2).sum(-1) + (
                ((mod[:, :, 1:].clip(-1, 1) - x[:, :, 1:].clip(-1, 1)) * sd) ** 2
            ).sum((-1, -2))
            energy.append(en)
            sat.append((abs(v) >= 1).mean(-1) if j else np.zeros_like(en))
            trials.append(mod.astype("f"))

        add("base", 0, 0)
        for seed in range(3):
            for method in ("cross", "plain"):
                vecs = []
                for j in range(6):
                    for t in types:
                        name = f"{method}_{seed}_{j}_{t}"
                        a = static if j == 0 or t == "static" else mu[:, :, j - 1]
                        if t == "shuffled":
                            a = np.roll(a, reps // 2, axis=1)
                        if t == "placebo":
                            a = place[:, :, j]
                        v = direct(name, a)
                        if t == "static":
                            vecs.append(v)
                        for rho in (
                            (0.05,) if cal or method == "plain" else (0.01, 0.05, 0.2)
                        ):
                            add(name + f"_{rho}", rho, j, v)
                        if not cal and method == "cross" and t == "prefix":
                            add(name + "_tilt", "tilt", j, v)
                            if j != 5:
                                add(name + "_equal", "equal", j, v)
                if not cal:
                    add(f"{method}_{seed}_all", "all", 0, np.stack(vecs, 2))
        q = []
        lat = []
        width = 96
        with k.share(m):
            stack = np.stack(trials, 2).reshape(2, -1, 6, 8, 3)
            for i in range(0, stack.shape[1], width):
                v = stack[:, i : i + width]
                n = v.shape[1]
                if n < width:
                    v = np.concatenate((v, stack[:, : width - n]), 1)
                a = torch.as_tensor(v, device=dev)
                torch.cuda.synchronize()
                start = time.perf_counter()
                p = self.graph(*ctx, a)[0]
                torch.cuda.synchronize()
                lat.append(time.perf_counter() - start)
                q.append(p[:, :n])
            y = torch.cat(q, 1).reshape(2, reps, len(names), 8, 3)
            delta = float((y[:, :, 0] - base).abs().max())
            assert delta < 0.001, delta
            order = ["det"]
            det = [x[:, :, 0]]
            for seed in range(3):
                det.append(x[:, :, 0] + np.sqrt(0.1) * direct("z" + str(seed), static))
                order.append("det_" + str(seed))
            a = torch.as_tensor(np.stack(det, 2).astype("f"), device=dev).reshape(
                2, -1, 8, 3
            )
            z = self.det(*ctx, a)[0].reshape(2, reps, 4, 8, 3)
        ps = [y, z]
        names += order
        for seed in range(3):
            v = torch.as_tensor(
                direct("w" + str(seed), static), device=dev, dtype=torch.float32
            ).reshape_as(base)
            ps.append(
                (y[:, :, 0] + np.sqrt(0.1) * v * base.new_tensor([0.05, 0.05, 0.005]))[
                    :, :, None
                ]
            )
            names.append("action_" + str(seed))
        p = torch.cat(ps, 2)
        if rank == 0 and first:
            put(self.out / "arms.json", names)
        return dict(
            p=p.flatten(1, 2).cpu().numpy(),
            energy=np.stack(energy, 2),
            sat=np.stack(sat, 2),
            latency=np.tile(lat, (2, 1)),
            error=np.full(2, delta),
        )


if __name__ == "__main__":
    tag = sys.argv[1]
    runset(
        Deployment,
        "deploy",
        tag,
        "cal" if tag in ("cal", "tiny", "check", "reference") else "eval",
    )
