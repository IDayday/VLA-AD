"""Matched E2 including recomposition, companion and one genuine output-layer AdamW step per ablation."""
from protocol import *
from cache_audit import modes
import torch

torch.set_num_threads(1)


def norm(g):
    return np.linalg.norm(g, axis=-1)


def cos(g, h):
    return (g * h).sum(-1) / np.maximum(norm(g) * norm(h), 1e-22)


def cat(k):
    return np.concatenate([a[k] for a in trials]).astype(float)


trials = []
for i in range(64):
    with np.load(W / "credit" / f"{i:02}.npz") as a:
        trials.append(dict(a))
grad = cat("g")
err = cat("errors")
r = cat("stats")
adv = cat("adv")
perms = np.load(W / "perms.npz")
man = perms["manip"]
gs = grad[:, :, :8].sum(2)
put(
    out / "residual.json",
    dict(
        batches=int(sum(a["count"] for a in trials)),
        plan=err[..., 0].max(),
        score=err[..., 1].max(),
        policy=err[..., 2].max(),
        after_mean=norm(grad[:, :, :6].sum(2) - grad[:, :, -2]).max(),
        total=norm(gs - grad[:, :, -1]).max(),
        relative=(norm(gs - grad[:, :, -1]) / norm(grad[:, :, -1])).max(),
    ),
)
names = [
    "offset",
    "within_target",
    "within_other",
    "SL",
    "between_fail",
    "between_other",
    "BC",
    "KL",
    "policy",
    "total",
]
a = torch.load(
    Path(os.environ["BANK_ROOT"]) / "outputs/goal93/C2/step-15000/actor.ckpt",
    weights_only=True,
    map_location="cpu",
)
base = torch.cat(
    [
        a["state_dict"]["agent.action_head.action_decoder.fc2." + k].flatten()
        for k in ["weight", "bias"]
    ]
)
assert base.numel() == 3075
del a


def step(g):
    # Vectorizing independent identical starts with no cross-row optimizer state.
    p = torch.nn.Parameter(base.expand(len(g), -1).clone())
    opt = torch.optim.AdamW(
        [p], lr=0.0001, weight_decay=0.0001, betas=(0.9, 0.95), foreach=False
    )
    u = torch.tensor(g, dtype=torch.float32)
    p.grad = u / torch.clamp(u.norm(dim=1, keepdim=True) + 1e-6, min=1)
    opt.step()
    return (p.detach() - base).numpy().astype(float)


gram = []
metrics = []
ablation = []
ix = np.arange(128)
focus = ix % 2
rng = np.random.default_rng(191966)
noise = rng.normal(size=(128, 3075))
noise /= norm(noise)[:, None]
for j, mode in enumerate(modes):

    def take_focus(q, k):
        return np.stack([q[t, k, :, t % 2] for t in ix])

    def companion(k):
        return np.stack([adv[t, k, :, 1 - t % 2] for t in ix])

    d = take_focus(r, j)
    diff = abs(companion(j) - companion(0))
    gf = grad[:, j]
    y = gf[:, -1]
    full = step(y)
    for label, use in [("all", np.ones(len(ix), bool)), ("change", man)]:
        h = gf[use]
        t = d[use]
        gram0 = (h @ h.transpose(0, 2, 1)).mean(0)
        for k, n in enumerate(names):
            gram.append(
                dict(
                    arm=mode,
                    layer=label,
                    component=n,
                    norm=norm(h[:, k]).mean(),
                    **dict(zip(names, gram0[k])),
                )
            )
        metrics.append(
            dict(
                arm=mode,
                layer=label,
                n=use.sum(),
                dual=int(t[:, :, 0].sum()),
                fail=t[:, :, 1].mean(),
                score_span=t[:, :, 2].mean(),
                mean_range=np.ptp(t[:, :, 3], axis=1).mean(),
                adv_sd=t[:, :, 4].mean(),
                companion_MAE=diff[use].mean(),
                companion_max=diff[use].max(),
                SL_norm=norm(h[:, 3]).mean(),
                within_norm=norm(h[:, 1]).mean(),
                policy_norm=norm(h[:, -2]).mean(),
                cos_total_iid=cos(y[use], grad[use, 0, -1]).mean(),
                shift_total_iid=norm(y[use] - grad[use, 0, -1]).mean(),
                step_norm=norm(full[use]).mean(),
            )
        )
    for k in [3, 1]:
        for control in [False, True]:
            sub = noise * norm(gf[:, k])[:, None] if control else gf[:, k]
            m = y - sub
            u = step(m)
            for label, use in [("all", np.ones(128, bool)), ("change", man)]:
                ablation.append(
                    dict(
                        arm=mode,
                        layer=label,
                        removed=names[k],
                        random=int(control),
                        gradient_diff=norm(sub[use]).mean(),
                        gradient_cos=cos(y, m)[use].mean(),
                        step_diff=norm(full[use] - u[use]).mean(),
                        step_cos=cos(full, u)[use].mean(),
                        step_norm=norm(u[use]).mean(),
                    )
                )
csvwrite(out / "gram.csv", gram)
csvwrite(out / "credit.csv", metrics)
csvwrite(out / "ablation.csv", ablation)
print(get(out / "residual.json"))
