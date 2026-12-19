from blocks19 import *
import io

out = W / "exports"
out.mkdir(exist_ok=True)
steps = []
dep = []
transition = []
replays = {}
for tag in "ds":
    a = get(W / (tag + "replay.json"))
    steps += a.pop("stats")
    dep += a.pop("dep")
    replays[tag] = a
csvwrite(out / "step_gradient.csv", steps)
csvwrite(out / "dependency.csv", dep)


def loadz(p):
    return dict(np.load(io.BytesIO(p.read_bytes())))


keys = [
    "native",
    "scale",
    "score_std",
    "before",
    "inc",
    "raw",
    "lp",
    "kl",
    "adv",
    "adv_before",
    "scores",
    "group_weight",
    "advantages",
    "chain",
    "mean",
    "core_pareto_valid_mask",
    "core_pareto_ep_floor_ok_mask",
    "core_pareto_pareto_front_mask",
]
a = [loadz(p) for p in sorted((W / "paired").glob("???A.npz"))]
assert len(a) == 128
for tag in ["d", "s", "paired_A"]:
    z = (
        loadz(W / (tag + "-base.npz"))
        if tag != "paired_A"
        else {k: np.concatenate([x["v_" + k] for x in a]) for k in keys}
    )
    u = z["raw"][:, 1:]
    end = z["before"].copy()
    end[:, -1] = end[:, -1].clip(-1, 1)
    assert np.max(abs(end - z["chain"][:, 1:])) < 2e-6
    n = len(u)
    for step, j, k in np.ndindex(5, 8, 3):

        def sel(x):
            return x[:, step, j, k]

        raw = sel(u)
        inc = sel(z["inc"])
        y = sel(z["before"])
        scale = sel(z["scale"])
        std = sel(z["score_std"])
        lp = sel(z["lp"])
        transition.append(
            dict(
                tag=tag,
                step=step + 1,
                point=j + 1,
                axis="xyh"[k],
                n=n,
                prior_std=sel(z["native"]).mean(),
                roll_std=scale.mean(),
                logp_std=std.mean(),
                roll_floor=((sel(z["native"]) < 0.04) & (scale > 0)).sum(),
                logp_floor=(std <= 0.100001).sum(),
                noise_clip=(raw != inc).sum(),
                action_clip=(abs(y) > 1).sum() if step == 4 else 0,
                logp_low=(lp <= -5).sum(),
                logp_high=(lp >= 2).sum(),
                proxy_kl=sel(z["kl"]).mean(),
                raw_half_square=(0.5 * raw**2).mean(),
                clip_half_square=(0.5 * (raw - inc) ** 2).mean(),
                reflection_half_square=(2 * raw**2).mean(),
            )
        )
    if tag == "paired_A":
        replays[tag] = {
            k: dict(
                mean=v.mean(),
                sd=v.std(),
                positive=(v > 0).mean(),
                negative=(v < 0).mean(),
                zero=(v == 0).mean(),
                minimum=v.min(),
                maximum=v.max(),
            )
            for k, v in z.items()
            if k.startswith(("adv", "group", "core"))
        }
        replays[tag]["draws"] = n
csvwrite(out / "transition.csv", transition)
replays["rechecked"] = get(W / "residual.json")
replays["complete"] = get(W / "fullcheck.json")
put(out / "replay.json", replays)
put(out / "manifest.json", get(W / "manifest.json"))
f = [loadz(W / "finite" / f"{j}.npz") for j in range(32)]
u = np.stack([z["u"] for z in f])
r = np.stack([z["r"] for z in f])
rows = []
for j, name in enumerate(
    ["single_PDMS", "center", "standardize", "pareto_preclip", "final"]
):
    y = r[:, :, :, j]
    v = y[:, 0] * u
    pos = (y[:, 0] - y[:, 1]) * u * 0.5

    def estimate(a):
        x = a.mean(1)
        return dict(
            mean=x.mean(),
            ci=np.percentile(
                np.random.default_rng(19401).choice(x, (5000, 32)).mean(1), [2.5, 97.5]
            ),
        )

    for l, d in enumerate([0.025, 0.05, 0.1]):
        b = r[:, 2 + l * 2]
        c = r[:, 3 + l * 2]
        fd = (b[:, :, j] - c[:, :, j]) / (2 * d)
        rows.append(
            dict(
                stage=name,
                step=d,
                samples=u.size,
                clusters=len(u),
                half_square=d * d / 2,
                score=estimate(v),
                paired=estimate(pos),
                finite=estimate(fd),
                gap=estimate(pos - fd),
                boundary_any=(b[:, :, 5] + c[:, :, 5] > 0).sum(),
                boundary_flip=(b[:, :, 5] != c[:, :, 5]).sum(),
                nc_flip=(b[:, :, 6] != c[:, :, 6]).sum(),
            )
        )
csvwrite(out / "finite.csv", rows)
print(rows[1])
