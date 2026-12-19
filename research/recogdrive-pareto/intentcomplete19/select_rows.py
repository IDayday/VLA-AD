"""Select supervised additions without substituting for any covered row or weakening an existing mask."""

from core import *
import core


def prepare():
    global ids, oldplans, oldpace
    inputs()
    ids = np.load(W / "frozen.npz")["ids"]
    oldplans = mem("plan")
    oldpace = mem("pace")


def readfile(k):
    data = {}
    for folder in ["replays", "evidence"]:
        f = W / folder / f"{k:05}.npz"
        with np.load(io.BytesIO(raw(f))) as z:
            if data:
                assert np.array_equal(data["row"], z["row"])
            data.update(z)
    assert np.array_equal(ids[k : k + 32], np.unique(data["row"]))
    return data


def select(i, a):
    old = existing(i)
    n = len(old)
    ok = safe(a["score"]) & ~a["back"] & np.isfinite(a["plan"]).all((1, 2))
    # A generated brake or start is subject to stronger tests than a released reference.
    generated = a["kind"] >= 6
    ok &= ~generated | (a["follow"] & a["physical"] & fpass(a["score"]))
    seen = set((p + 0.0).tobytes() for p in oldplans[old])
    keys = a["parent"]
    known = keys >= 0
    ok &= ~known | ((core.mask[keys] == 0) & (core.mapid[keys] < 0))
    for j in np.flatnonzero(ok):
        key = (a["plan"][j] + 0.0).tobytes()
        if key in seen:
            ok[j] = False
        seen.add(key)
    use = np.flatnonzero(ok)
    if not len(use):
        return use
    s = a["score"][use]
    src = a["kind"][use]
    # Keep source quality independent of intent. Relax only when no pair exists at a stronger tier.
    physical = a["physical"][use]
    follow = a["follow"][use]
    quality = np.select(
        [
            physical & follow & fpass(s),
            physical & follow & (s[:, 5] > 0),
            physical & follow,
            follow & fpass(s),
            follow & (s[:, 5] > 0),
            follow,
        ],
        [0, 1, 2, 3, 4, 5],
        default=6,
    )
    p = np.concatenate([oldplans[old], a["plan"][use]])
    y = np.r_[core.mapid[old], a["intent"][use]]
    q = np.r_[np.full(n, -1), quality]
    prior = np.r_[
        np.zeros(n),
        0.45 * (src == 5)
        + 0.25 * (src == 3)
        + 0.12 * (src == 4)
        + 0.3 * (a["evidence"][use] != 3)
        + 0.09 * s[:, 4]
        + 0.12 * s[:, 5]
        + 0.01 * s[:, -1],
    ]
    xy = p[:, :, :2].astype("f8")
    dist = np.max(np.linalg.norm(xy[:, None] - xy[None, :], axis=3), axis=2)
    levels = np.maximum(q[:, None], q[None, :])
    trial = np.triu(np.ones_like(dist, bool), 1) & (levels >= 0) & (dist > 0)
    if not trial.any():
        return use[:1]
    sep = trial & (dist >= 0.25)
    if not sep.any():
        sep = trial
    level = levels[sep].min()
    sep &= levels == level
    utility = (
        prior[:, None]
        + prior[None, :]
        - 0.8 * (q[:, None] + q[None, :])
        + 1.8 * (y[:, None] != y[None, :])
        + 0.15 * np.minimum(dist, 5.0)
    )
    if not (dist[sep] >= 0.25).any():
        utility = dist
    pair = np.unravel_index(np.argmax(np.where(sep, utility, -np.inf)), dist.shape)
    keep = list(range(n)) + [j for j in pair if j >= n]
    # Preserve scarce new primary classes, good GT references and different timing within a class.
    for j in np.argsort(q - 0.4 * prior, kind="stable"):
        if len(keep) >= n + 8:
            break
        if j < n or q[j] > 0 or j in keep:
            continue
        delta = dist[j, keep].min()
        if delta >= 0.25 and (y[j] not in y[keep] or src[j - n] == 5 or delta >= 1.25):
            keep.append(j)
    return use[np.array(keep[n:], int) - n]


def process(k):
    a = readfile(k)
    off = np.r_[0, np.flatnonzero(np.diff(a["row"])) + 1, len(a["row"])]
    keep = []
    info = []
    for l, r in zip(off, off[1:]):
        i = a["row"][l]
        d = {m: v[l:r] for m, v in a.items()}
        j = select(i, d)
        keep.extend(j + l)
        before = oldplans[existing(i)]
        p = np.concatenate([before, d["plan"][j]])
        seen = d["kind"] < 6
        diff = np.max(abs(d["score"][seen] - d["release"][seen])) if seen.any() else 0.0
        info.append(
            [
                i,
                len(before),
                len(j),
                len(p),
                separated(p),
                r - l,
                seen.sum(),
                diff,
                int(safe(d["score"]).sum()),
                (d["back"] & safe(d["score"])).sum(),
                int((~d["follow"][j]).sum()),
                int((~d["physical"][j]).sum()),
                int((~fpass(d["score"][j])).sum()),
            ]
        )
    keep = np.array(keep, int)
    packed(W / "selected" / f"{k:05}.npz", info=np.array(info), **{key: v[keep] for key, v in a.items()})


if __name__ == "__main__":
    prepare()
    out = W / "selected"
    out.mkdir(exist_ok=True)
    todo = set(range(0, len(ids), 32)) - set(int(p.stem) for p in out.glob("*.npz"))
    while todo:
        files = sorted(todo & set(int(p.stem) for p in (W / "evidence").glob("*.npz")))
        if not files:
            time.sleep(5)
            continue
        for k in files:
            process(k)
            todo.remove(k)
            if len(todo) % 24 == 0:
                print("pending", len(todo), time.ctime())
