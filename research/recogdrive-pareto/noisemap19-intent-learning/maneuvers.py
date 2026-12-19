"""Eight NAVSIM motion families. Shapes are absolute ego-frame poses at 2 Hz.

Rule and moment conventions follow ManeuverFlow, Appendix S5-S12 and
https://github.com/wyh-autonomy/maneuverflow/blob/main/navsim/agents/maneuverflow/mgmp_prior.py
The DDIM mapping and within-scene choice below are local experimental choices.
"""
import numpy as np

NAMES = ("stop_slow", "cruise", "accelerate", "decelerate",
         "left_change", "left_turn", "right_change", "right_turn")
ARMS = ("c2", "gt", "multi", "intent", "prior", "joint", "balanced")
CENTER = np.array([2.950225591659546, .0607292577624321])
SCALE = np.array([4.52533745765686, 5.0728104040026665])


def increments(p):
    a = np.asarray(p, dtype=np.float64)
    if a.ndim != 3 or a.shape[1:] != (8, 3) or not np.isfinite(a).all():
        raise ValueError("expected finite [N,8,3] relative poses with radian heading")
    return np.diff(a[..., :2], axis=1, prepend=np.zeros((len(a), 1, 2)))


def classify(p):
    a = np.asarray(p, dtype=np.float64)
    steps = np.linalg.norm(increments(a), axis=-1)
    d = np.linalg.norm(a[:, -1, :2] - a[:, 0, :2], axis=-1)
    yaw = np.rad2deg(a[:, :, 2].mean(1))
    trend = steps[:, 4:].mean(1) - steps[:, :4].mean(1)
    return np.select([d < 5, yaw > 13, yaw > 4.5, yaw < -13, yaw < -4.5,
                      trend > .25, trend < -.25], [0, 5, 4, 7, 6, 2, 3], default=1)


def prepare(items):
    """Categorize planned vs achieved motion. The latter defines our intervention."""
    mat = np.zeros((8, 8), dtype=int)
    frame_hist, n_ids = np.zeros(9, int), np.zeros(8, int)
    for r in items:
        plan, label = classify(r["p"]), classify(r["track"])
        np.add.at(mat, (plan, label), 1)
        keep = []
        for i in range(len(label)):
            if not any(label[i] == label[j] and np.linalg.norm(
                    r["track"][i, :, :2] - r["track"][j, :, :2], axis=1).max() < .25
                       for j in keep):
                keep.append(i)
        keep = np.array(keep, dtype=int)
        bins = {int(k): keep[label[keep] == k] for k in np.unique(label[keep])}
        r.update(ids=keep, labels=label, bins=bins, support=np.isin(np.arange(8), list(bins)))
        frame_hist[len(bins)] += 1
        n_ids += np.bincount(label[keep], minlength=8)
    return dict(plan_track=mat.tolist(), counts=n_ids.tolist(),
                frames_by_number_of_labels=frame_hist.tolist(),
                multi_class_frames=int(frame_hist[2:].sum()), frames=len(items))


def _moments(p):
    xy = (increments(p) - CENTER) / SCALE
    psi = p[..., 2].astype(float)
    s, c = np.sin(psi).mean(0), np.cos(psi).mean(0)
    angle = np.arctan2(s, c)
    sd = np.sqrt(-2 * np.log(np.hypot(s, c).clip(1e-6, 1)))
    return (np.column_stack((xy.mean(0), angle)),
            np.column_stack((xy.std(0).clip(min=.03), sd.clip(min=.05))))


def fit_gaussians(items, beta=.65, minimum=5):
    """Fit plans grouped by tracked class. No estimator of mode separation."""
    if not 0 <= beta <= 1:
        raise ValueError(beta)
    p = np.concatenate([r["p"][r["ids"]] for r in items])
    y = np.concatenate([r["labels"][r["ids"]] for r in items])
    if not len(y):
        raise ValueError("No verified non-GT plan in fit split")
    base, scale = _moments(p)
    means, sigmas = [], []
    counts = np.bincount(y, minlength=8)
    for k in range(8):
        mu, std = _moments(p[y == k]) if counts[k] >= minimum else (base, scale)
        means.append(mu)
        sigmas.append(std)
    means, sigmas = np.stack(means), np.stack(sigmas)
    off = means - base
    off[..., 2] = np.arctan2(np.sin(off[..., 2]), np.cos(off[..., 2]))
    # Whiten relative to the training pool, then partially mix standard Gaussian.
    # Keep the raw moments for audit. This is a diagonal source, not a DDIM kernel.
    m = beta * (off / scale).clip(-3., 3.)
    s = np.sqrt(1 - beta**2 + beta**2 * (sigmas / scale).clip(.1, 3.)**2)
    return dict(mu=means, sigma=sigmas, counts=counts, fallback=counts < minimum,
                loc=m.astype("f"), std=s.astype("f"), beta=np.array(beta))


def select(r, arm, epoch, rng, order):
    """One target per frame. Average exposure to each supported class is equal in balanced."""
    if arm == "gt" or not len(r["ids"]):
        return r["gt"], -1
    if arm == "balanced":
        i = rng.choice(r["bins"][order[epoch % len(order)]])
    else:
        i = rng.choice(r["ids"])
    return r["p"][i], int(r["labels"][i])


def encoding(labels, arm, prior):
    labels = np.asarray(labels, dtype=int).reshape(-1)
    if arm not in ARMS or np.any((labels < -1) | (labels >= 8)):
        raise ValueError("unknown arm or class")
    z = np.zeros((len(labels), 8), dtype="f")
    loc = np.zeros((len(labels), 8, 3), dtype="f")
    std = np.ones_like(loc)
    keep = labels >= 0
    if arm in ("intent", "joint", "balanced"):
        z[keep, labels[keep]] = 1.
    if arm in ("prior", "joint", "balanced"):
        loc[keep] = prior["loc"][labels[keep]]
        std[keep] = prior["std"][labels[keep]]
    return z, loc, std


def router_targets(items, temperature=.05):
    """Equal mass on witnessed classes plus a soft reward tie breaker."""
    out = np.zeros((len(items), 8))
    for i, r in enumerate(items):
        if not r["bins"]:
            out[i, classify(r["gt"][None])[0]] = 1.
            continue
        idx = np.array(sorted(r["bins"]))
        reward = np.array([r["score"][r["bins"][k], 0].max() for k in idx])
        w = np.exp((reward - reward.max()) / temperature)
        out[i, idx] = .75 / len(idx) + .25 * w / w.sum()
    return out


def allocate(probs, budget=16):
    """Top-3 largest-remainder method. Ties break in class order."""
    p = np.asarray(probs, dtype=float)
    if p.shape != (8,) or (p < 0).any() or not np.isfinite(p).all() or p.sum() <= 0:
        raise ValueError("invalid probabilities")
    top = np.argsort(-p, kind="stable")[:3]
    slots = budget * p[top] / p[top].sum()
    n = np.floor(slots).astype(int)
    n[np.argsort(n-slots, kind="stable")[:budget - n.sum()]] += 1
    return np.repeat(top, n)
