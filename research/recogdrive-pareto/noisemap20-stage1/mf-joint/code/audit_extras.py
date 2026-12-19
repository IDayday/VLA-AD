"""Independent likelihood, alignment and constrained update calculations. No calls to the training functions."""
import numpy as np

SCALE = np.sqrt(2.0)
B = 0.7


def reconstruct(features, h):
    y = np.einsum("tnf,tazfd->tanzd", features, h)
    return y[..., :24], y[..., 24:] / SCALE


def loglike(xi, m, l):
    return (
        -12 * np.log(2 * np.pi)
        - l.sum(-1)
        - 0.5 * ((xi - m) ** 2 / np.exp(2 * l)).sum(-1)
    )


def kl(new, old):
    m, l = new
    mu, log = old
    return (
        log - l + 0.5 * ((np.exp(2 * l) + (m - mu) ** 2) / np.exp(2 * log) - 1)
    ).sum(-1)


def extra(d, f, b, check, r, grad, start, end):
    z = d["z"]
    idx = np.indices(z.shape)

    def pick(t):
        return t[idx[0], idx[1], idx[2], z]

    x = f / np.linalg.norm(f, axis=-1, keepdims=True)
    h = d["before_h"]
    old = reconstruct(x, h)
    new = reconstruct(x, d["after_h"])
    m, l = (pick(y) for y in old)
    m2, l2 = (pick(y) for y in new)
    e = d["eta"]
    xi = d["latent"]
    # The scorer received the fp32 version. Evaluate the density at the original draw.
    np.testing.assert_array_equal(xi.astype("f"), d["eps"].reshape(xi.shape))
    check("sample", xi, m + np.exp(l) * e, 3e-6)
    ll = loglike(xi, m, l)
    for key, pp in zip(
        ["target", "behavior", "marginal"], [pick(d["p"]), d["qslot"], pick(d["q"])]
    ):
        check("log_" + key, np.log(pp) + ll, d["log_" + key], 3e-6)
    check(
        "log_initial",
        pick(np.broadcast_to(b[:, None], d["p"].shape))
        - 12 * np.log(2 * np.pi)
        - 0.5 * (xi * xi).sum(-1),
        d["log_init"],
        3e-6,
    )
    # Reconstruct the leave-one-out baseline literally per position and sample group.
    same = (z[..., None] == z[..., None, :]) & (~np.eye(16, dtype=bool))
    n = same.sum(-1)
    alt = np.where(n > 0, np.sum(same * r[..., None, :], -1) / np.maximum(n, 1), B)
    np.testing.assert_array_equal(n, d["other"])
    assert np.all(n[:, 3] == 1)
    check("leave_out", alt, d["baseline"])
    centered = (xi - m) / np.exp(l)
    v = np.concatenate(
        [(xi - m) / np.exp(2 * l), (centered * centered - 1) / SCALE], axis=-1
    )
    tmp = (r - alt) * d["iw"]
    # Contract scores without using the training reduction.
    piece = np.einsum("tanks,tankz->tanzs", v * tmp[..., None], np.eye(8)[z])
    estimate = np.einsum("tnf,tanzs->tazfs", x, piece) / 256.0
    check("score_gradient", estimate, d["grad_h"], 2e-6)
    pre = h + d["grad_h"] * np.repeat([0.2, 0.05], 24)
    S = pre.reshape(*pre.shape[:-1], 2, 24)
    norms = np.linalg.norm(S, axis=(-3, -1))
    scales = np.minimum(1, np.array([1.0, 1 / SCALE]) / np.maximum(norms, 1e-300))
    np.testing.assert_array_equal(scales < 1, d["projected"])
    check(
        "parameter_update",
        (S * scales[..., None, :, None]).reshape(h.shape),
        d["after_h"],
    )
    check(
        "step_ratio",
        np.exp(np.log(pick(end)) + loglike(xi, m2, l2) - d["log_target"]),
        d["post_ratio"],
        3e-6,
    )
    zero = tuple(np.zeros_like(xx) for xx in old)
    kl0 = kl(new, zero)
    assert kl0.max() <= (np.e - 1) / 2 + 1.0e-8
    noise = (end * kl0).sum(-1)
    previous = (end * kl(new, old)).sum(-1)
    check(
        "step_kl",
        np.stack([(end * np.log(end / start)).sum(-1), previous], -1),
        d["step_kl"],
        2.0e-6,
    )
    log_start = b[:, None]
    check(
        "base_kl",
        np.stack([(end * (np.log(end) - log_start)).sum(-1), noise], -1),
        d["base_kl"],
        2.0e-6,
    )
    assert (np.isfinite(h)).all()
    ratio = d["post_ratio"]
    return dict(
        noise_KL_base=noise.mean(-1),
        noise_KL_step=previous.mean(-1),
        route_KL_base=d["base_kl"][..., 0].mean(-1),
        joint_KL_base=d["base_kl"].sum(-1).mean(-1),
        joint_KL_step=d["step_kl"].sum(-1).mean(-1),
        mean_length=(end * np.linalg.norm(new[0], axis=-1)).sum(-1).mean(-1),
        log_scale_length=(end * np.linalg.norm(new[1], axis=-1)).sum(-1).mean(-1),
        scale_change_rms=(end * ((np.exp(new[1]) - 1) ** 2).mean(-1)).sum(-1).mean(-1)
        ** 0.5,
        projected_mean=d["projected"][..., 0].mean(-1),
        projected_scale=d["projected"][..., 1].mean(-1),
        joint_outside20=(abs(ratio - 1) > 0.2).mean((-1, -2)),
        mean_abs_joint_ratio=abs(ratio - 1).mean((-1, -2)),
        baseline_present=(n > 0).mean((-1, -2)),
        noise_grad_mean=np.linalg.norm(
            estimate[..., :24].reshape(len(z), 4, -1), axis=-1
        ),
        noise_grad_scale=np.linalg.norm(
            estimate[..., 24:].reshape(len(z), 4, -1), axis=-1
        ),
    )
