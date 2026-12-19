"""Second search on remaining poorly tracked or near-identical pairs. Never modify an accepted base row."""

from core import *
import core
import select_rows as sel
import map_labels as ml
import local_score
from multiprocessing import get_context


def profiles(v, ref):
    # Integrate at half-second knots. Clip curvature via speed-dependent yaw and lateral acceleration limits.
    x = np.vstack([np.zeros(3), ref.astype(float)])
    u = np.linalg.norm(np.diff(x[:, :2], axis=0), axis=1) * 2
    times = np.arange(1.0, 9.0) * 0.5
    acc = np.linspace(-4.2, 1.5, 13)
    hard = np.maximum(0, v + acc[:, None] * (times - 0.25))
    speed = np.vstack(
        [
            hard,
            u[None, :] * np.linspace(0.35, 1.12, 10)[:, None],
            np.maximum(v, 0) * np.exp(-(times - 0.25) / np.linspace(0.12, 3.0, 14)[:, None]),
        ]
    )
    runs = []
    for pick in (speed, np.clip(speed, 0, None)):
        initial = v + np.zeros(len(pick))
        out = []
        for step in pick.T:
            initial = initial + np.clip(step - initial, -2.85, 2.15)
            out.append(initial.copy())
        vels = np.stack(out, 1)
        if pick is not speed:
            vels = (vels + np.column_stack([np.full(len(pick), v), vels[:, :-1]])) / 2
        runs.append(vels)
    vels = np.vstack(runs)
    s = np.cumsum(vels * 0.5, 1)
    hg = np.interp(s, np.r_[0, u.cumsum() * 0.5], np.unwrap(x[:, 2]))
    curve = np.linspace(-0.16, 0.16, 9)
    heads = np.concatenate(
        [
            hg[None, :, :],
            0.55 * hg[None, :, :],
            1.25 * hg[None, :, :],
            np.clip(curve[:, None, None] * s, -1.4, 1.4),
        ],
        0,
    ).reshape(-1, 8)
    speeds = np.tile(vels, (len(heads) // len(vels), 1))
    out = []
    x = y = h = np.zeros(len(heads))
    for hd, b in zip(heads.T, speeds.T):
        limit = 0.5 * np.minimum(0.94, np.minimum(4.0 / np.maximum(b, 0.05), 0.247 * b))
        dh = np.clip(hd - h, -limit, limit)
        x = x + 0.5 * b * np.cos(h + 0.5 * dh)
        y = y + 0.5 * b * np.sin(h + 0.5 * dh)
        h = h + dh
        out.append(np.stack([x, y, h], axis=1))
    p = np.stack(out, axis=1).astype("f")
    p = p[valid(p, v) & ~out_back(p)]
    p = p[np.sort(np.unique(p.reshape(len(p), 24), axis=0, return_index=True)[1])]
    if len(p) > 180:
        p = p[np.random.default_rng(170).choice(len(p), 180, replace=False)]
    return p


def improve(i, d):
    gt = sel.oldplans[gtkeys[i]]
    p = profiles(v0[i], gt)
    if not len(p):
        return d
    y, z = local_score.drive(i, p)
    o = origin[i]
    cs = np.cos(o[2])
    sn = np.sin(o[2])
    z[:, :, :2] = (z[:, :, :2] - o[:2]) @ np.array([[cs, -sn], [sn, cs]])
    z[:, :, 2] = (z[:, :, 2] - o[2] + np.pi) % (2 * np.pi) - np.pi
    err = np.linalg.norm(p[:, :, :2] - z[:, :, :2], axis=2)
    ok = (
        fpass(y)
        & (err.mean(1) <= 1)
        & (err.max(1) <= 2)
        & (np.abs((z[:, :, 2] - p[:, :, 2] + np.pi) % (2 * np.pi) - np.pi).max(1) < 0.35)
    )
    forbidden = set((p + 0.0).tobytes() for p in sel.oldplans[groups(i)])
    ok &= np.array([(q + 0.0).tobytes() not in forbidden for q in p])
    if not ok.any():
        return d
    p = p[ok]
    y = y[ok]
    z = z[ok].astype("f")
    intent, conf, back, pl, tr = ml.labels(i, p, z)
    extra = dict(
        row=np.full(len(p), i, "i4"),
        plan=p,
        release=np.full(y.shape, np.nan, "f"),
        score=y.astype("f"),
        track=z,
        kind=np.full(len(p), 7, "i1"),
        slot=np.full(len(p), -3, "i4"),
        parent=np.full(len(p), -1, "i4"),
        physical=np.ones(len(p), bool),
        follow=np.ones(len(p), bool),
        intent=intent,
        evidence=conf,
        back=back,
        plan_topo=pl,
        track_topo=tr,
    )
    pool = {k: np.concatenate([d[k], extra[k]]) for k in d}
    idx = sel.select(i, pool)
    return {k: v[idx] for k, v in pool.items()}


def work(k):
    name = f"{k:05}.npz"
    src = W / "selected" / name
    out = W / "refined" / name
    if out.exists():
        return
    with np.load(io.BytesIO(raw(src))) as z:
        info = z["info"]
        issue = (info[:, 4] == 0) | (info[:, 10] > 0) | (info[:, 11] > 0)
        if not issue.any():
            packed(out, skip=np.array(True))
            return
        a = {key: z[key] for key in z.files if key != "info"}
    res = []
    changed = 0
    for row, bad in zip(info, issue):
        i = int(row[0])
        d = {k: v[a["row"] == i] for k, v in a.items()}
        if bad:
            good = improve(i, d)
            if (good["kind"] == 7).any():
                d = good
                changed += 1
        res.append(d)
    packed(out, info=info, **{k: np.concatenate([r[k] for r in res]) for k in a})
    print(k, "cases", issue.sum(), "helped", changed, flush=True)


if __name__ == "__main__":
    ml.setup()
    sel.prepare()
    local_score.setup()
    with np.load(W / "frozen.npz") as z:
        v0 = z["v"]
        origin = z["origin"]
    gtkeys = mem("expert.ids")
    out = W / "refined"
    out.mkdir(exist_ok=True)
    todo = set(range(0, len(sel.ids), 32))
    with get_context("fork").Pool(2) as pool:
        while todo:
            ready = sorted(todo & set(int(p.stem) for p in (W / "selected").glob("*.npz")))
            if not ready:
                time.sleep(4)
                continue
            for k in pool.imap_unordered(work, ready):
                pass
            todo.difference_update(ready)
    print("done", time.ctime())
