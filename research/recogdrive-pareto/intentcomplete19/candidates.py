"""Only visit rows missing a spatially distinct pair. Retain source slots and check both score tables."""

import core
from core import *
from multiprocessing import get_context
import local_score

OUT = W / "replays"


def initialize():
    global paths, v0, orig, plan, gtkeys, ids, short
    inputs()
    paths = load_sta()
    plan = mem("plan")
    gtkeys = mem("expert.ids")
    d = np.load(W / "frozen.npz")
    ids = d["ids"]
    v0 = d["v"]
    orig = d["origin"]
    x = np.load(W / "gaps.npy")
    short = set(x[x[:, 11] == 0, 0].astype(int))
    local_score.setup()


def brakes(v, p):
    # Fit distance on the reference arc, with a smooth change in speed.
    # The low-speed stop families can brake to rest before the end of the horizon.
    t = np.arange(1, 9) * 0.5
    b = np.maximum(v, 0.0)
    tau = np.array([0.12, 0.2, 0.32, 0.5, 0.75, 1.0, 1.6, 2.2, 3.0, 5.0, 10.0])[:, None]
    fast = b * tau * (1 - np.exp(-t / tau))
    warm = (
        b * t
        + np.array([0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])[:, None] * (t / 4) ** 2
    )
    v2 = np.linspace(0, max(2 * b, 3), 13)
    ramp = b * t + (v2[:, None] - b) * t**2 / 8.0
    profiles = np.vstack([fast, warm, ramp])
    ref = np.vstack([np.zeros(3), p])
    ds = np.linalg.norm(np.diff(ref[:, :2], axis=0), axis=1)
    ref[:, 2] = np.unwrap(ref[:, 2])
    arc = np.r_[0, np.cumsum(ds)]
    s = np.linspace(0, max(arc[-1], 1.0), 25)
    hd = np.interp(s, arc, ref[:, 2])
    hd -= hd[0]
    hd = np.clip(hd, -0.24 * s, 0.24 * s)
    d = np.diff(s)
    theta = (hd[:-1] + hd[1:]) / 2
    center = np.vstack([np.zeros(2), np.cumsum(d[:, None] * np.c_[np.cos(theta), np.sin(theta)], axis=0)])
    tail = np.maximum(profiles - s[-1], 0)
    curve = np.stack(
        [
            np.interp(profiles, s, center[:, k]) + tail * q
            for k, q in enumerate([np.cos(hd[-1]), np.sin(hd[-1])])
        ]
        + [np.interp(profiles, s, hd)],
        -1,
    )
    straight = np.stack([profiles, profiles * 0, profiles * 0], 2)
    return np.concatenate([curve, straight]).astype("f")


def bank(i):
    p, s, ids32 = raw_sta(i, paths)
    d = D / paths[i][1]
    contract = json.loads(raw(d / "ALL_SCORES.json"))
    assert contract["token"] == paths[i][0] and contract["passed"]
    n = contract["candidates"]
    assert n <= len(p) and (ids32 < n).all()
    expert = json.loads(raw(d / "expert.json"))
    gt = plan[gtkeys[i]]
    assert np.max(abs(gt - np.array(expert["trajectory"]))) < 0.001
    src = np.full(n, 4, "i1")
    src[ids32] = 3
    p = np.concatenate([p[:n], gt[None]]).astype("f")
    s = np.vstack([s[:n], expert["labels"]])
    src = np.r_[src, np.int8(5)]
    ok = safe(s) & np.isfinite(s).all(1) & np.isfinite(p).all((1, 2)) & ~out_back(p)
    arr = np.flatnonzero(ok)
    assert len(arr)
    p = p[arr]
    s = s[arr]
    src = src[arr]
    slots = np.where(src == 5, -1, arr)
    old = groups(i)
    by = {a.tobytes(): k for k, a in zip(old, plan[old])}
    phys = valid(p, v0[i])
    full = fpass(s)
    score = (
        5 * phys.astype(float)
        + 3 * full
        + 1.5 * (s[:, 5] > 0.99)
        + s[:, 4]
        + 0.2 * (src == 3)
        + 0.3 * (src == 5)
        + 0.2 * s[:, -1]
    )
    # Deduplicate known masked/retained rows first. These cannot re-enter the new set.
    keys = np.array([by.get(a.tobytes(), -1) for a in p], dtype=int)
    score[(keys >= 0) & ((core.mask[keys] != 0) | (core.mapid[keys] >= 0))] = -np.inf
    take = []
    cls = pace(p)
    if np.isfinite(score).any():
        for j in range(4):
            good = np.flatnonzero((cls == j) & np.isfinite(score))
            if len(good):
                take.append(good[np.argmax(score[good])])
        spread = np.full(len(p), np.inf)
        order = np.argsort(-score, kind="stable")
        seen = set()
        for jj in list(order[:1]) + take:
            if jj not in seen:
                spread = np.minimum(
                    spread, np.max(np.linalg.norm(p[:, :, :2] - p[jj, :, :2], axis=2), axis=1)
                )
                seen.add(jj)
        take = [int(order[0])] + [j for j in take if j != order[0]]
        if np.any((src == 5) & np.isfinite(score)):
            take.append(len(p) - 1)
        for _ in range(12):
            if not np.any(np.isfinite(score) & (spread > 0.035)):
                break
            k = np.argmax(np.where(spread > 0.035, score + 1.7 * np.minimum(spread, 3), -np.inf))
            take.append(k)
            spread = np.minimum(spread, np.max(np.linalg.norm(p[:, :, :2] - p[k, :, :2], axis=2), axis=1))
        # Include the spatial extremes to preserve pairs straddling a near-stop.
        for cond in [phys & full, phys, np.ones(len(p), bool)]:
            good = np.flatnonzero(cond & np.isfinite(score))
            if len(good):
                pos = p[good, :, :2].reshape(len(good), -1)
                k = np.ptp(pos, axis=0).argmax()
                take.extend([good[pos[:, k].argmin()], good[pos[:, k].argmax()]])
    take = np.array(list(dict.fromkeys(take)), int)
    p, s, src, slots, keys = [x[take] for x in (p, s, src, slots, keys)]
    if i in short or not separated(p[valid(p, v0[i])]):
        trial = brakes(v0[i], gt)
        trial = trial[valid(trial, v0[i]) & ~out_back(trial)]
        seen = set(a.tobytes() for a in p) | set(by)
        js = []
        for j, a in enumerate(trial):
            if a.tobytes() not in seen:
                js.append(j)
                seen.add(a.tobytes())
        q = trial[js]
        p = np.concatenate([p, q])
        src = np.append(src, np.full(len(q), 6, "i1"))
        slots = np.append(slots, np.full(len(q), -2))
        keys = np.append(keys, np.full(len(q), -1))
        s = np.vstack([s, np.full((len(q), 7), np.nan)])
    assert len(p) > 0
    return p, s, src, slots, keys


def compute(i):
    p, s, src, slots, keys = bank(i)
    y, z = local_score.drive(i, p, check=(i % 400 == 0))
    o = orig[i]
    h = o[2]
    c = np.cos(h)
    u = np.sin(h)
    z[:, :, :2] = (z[:, :, :2] - o[:2]) @ np.array([[c, -u], [u, c]])
    z[:, :, 2] = (z[:, :, 2] - h + np.pi) % (np.pi * 2) - np.pi
    ok = valid(p, v0[i])
    delta = np.linalg.norm(p[:, :, :2] - z[:, :, :2], axis=2)
    match = (
        (delta.mean(1) <= 1)
        & (delta.max(1) <= 2)
        & (np.abs((z[:, :, 2] - p[:, :, 2] + np.pi) % (2 * np.pi) - np.pi).max(1) < 0.35)
    )
    return dict(
        row=np.full(len(p), i, "i4"),
        plan=p,
        release=s.astype("f"),
        score=y.astype("f"),
        track=z.astype("f"),
        kind=src,
        slot=slots.astype("i4"),
        parent=keys.astype("i4"),
        physical=ok,
        follow=match,
    )


def chunk(k):
    f = OUT / f"{k:05}.npz"
    todo = ids[k : k + 32]
    if not f.exists():
        blocks = [compute(i) for i in todo]
        packed(f, **{a: np.concatenate([z[a] for z in blocks]) for a in blocks[0]})
    return k


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    initialize()
    print("start", time.ctime(), len(ids), len(short))
    ix = list(range(0, len(ids), 32))
    ix.sort(key=lambda j: -sum(int(k in short) for k in ids[j : j + 32]))
    with get_context("fork").Pool(int(os.getenv("WORKERS", "10"))) as pool:
        for j, k in enumerate(pool.imap_unordered(chunk, ix)):
            if j % 8 == 0:
                print(j, k, time.ctime(), flush=True)
    print("done", time.ctime())
