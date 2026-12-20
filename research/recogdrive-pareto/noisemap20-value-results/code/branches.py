"""Keep old schedules intact, test exact split identities and pair path-proxy alternatives."""
import os, hashlib, json
from pathlib import Path
import numpy as np
from stats20 import ROOT, P1, GROUP, dump, sha


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


oldroot = P1 / "attribution/e50/g19"
meta = json.loads((oldroot / "table.json").read_bytes())
bank = Path(os.environ["NAV8"])
s = np.load(Path(os.environ["HIGH"]).parent / "v1.npy", mmap_mode="r")
label = np.load(P1 / "design/label.npy")
ptr = np.load(bank / "offset.npy")
plans = np.load(bank / "plan.npy", mmap_mode="r")
a = dict(np.load(oldroot / "targets.npz"))
b = dict(np.load(ROOT / "audit/split.private.npz"))
rows, z, old = a["rows"], a["z"], a["G0"]
for k in ["rows", "z"]:
    np.testing.assert_array_equal(a[k], b[k])
names = ["repair", "refresh"]
mask = b["repair"] != old
assert not (mask & (b["refresh"] != old)).any()
np.testing.assert_array_equal(np.where(mask, b["repair"], b["refresh"]), a["G1"])
assert mask.sum() == 9474 and (b["refresh"] != old).sum() == 84417
rng = np.random.default_rng(20261220)
groups = GROUP[rows][None, :] * 8 + z
match = old.copy()


def histogram(mask):
    return np.bincount(groups[mask].astype(int), minlength=int(groups.max() + 1))


need = histogram(mask)
u = np.flatnonzero(b["refresh"] != old)
ix = u[rng.permutation(len(u))]
ids = groups.ravel()[ix]
order = np.argsort(ids, kind="stable")
starts = np.r_[0, np.flatnonzero(np.diff(ids[order])) + 1]
rank = np.arange(len(ix)) - np.repeat(starts, np.diff(np.r_[starts, len(ix)]))
chosen = ix[order[rank < need[ids[order]]]]
match.flat[chosen] = b["refresh"].ravel()[chosen]
b["matched"] = match
names.append("matched")
report = dict(
    unmatched_repair=int(mask.sum() - len(chosen)),
    matched_refresh=int(len(chosen)),
    arms={},
    pairs={},
)
for name in ["G3a", "G3b"]:
    b[name] = np.load(ROOT / "slots" / (name + ".npy"), mmap_mode="r")[50:60]
rng = np.random.default_rng(20261220)
rng.random(old.shape)
ranks = rng.random(old.shape)


def geom(idx):
    p = np.vstack([np.zeros((1, 2)), plans[idx, :, :2]])
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return p, t


def ok(x, y):
    p, t = x
    q, u = y
    end = min(t[-1], u[-1])
    if end < 5:
        return False
    k = np.linspace(0, end, int(np.ceil(end / 0.5)) + 1)
    dist = sum(
        (np.interp(k, t, p[:, j]) - np.interp(k, u, q[:, j])) ** 2 for j in range(2)
    )
    return dist.mean() <= 0.25


b.update(G4a=old.copy(), G4b=old.copy())
count = 0
for e, i in zip(*np.where(b["G3b"] != old)):
    j = rows[i]
    pool = np.arange(ptr[j], ptr[j + 1])
    sel = (label[pool] == z[e, i]) & (s[pool][:, [1, 2, 4, 5, 6]] >= 0.999999).all(1)
    ref = geom(old[e, i])
    cand = [k for k in pool[sel] if ok(ref, geom(k))]
    high = [k for k in cand if s[k, 0] >= 0.8]
    if not high:
        continue
    count += 1
    for name, c in [("G4a", cand), ("G4b", high)]:
        b[name][e, i] = c[int(len(c) * ranks[e, i])]
report["G4_eligible_geometry_only"] = count
names += ["G3a", "G3b", "G4a", "G4b"]
for name in names:
    target = b[name]
    changed = target != old
    assert target.shape == z.shape == (10, 85109)
    np.testing.assert_array_equal(label[target], z)
    assert ((target >= ptr[rows]) & (target < ptr[rows + 1])).all()
    r = s[target[changed]]
    assert (r[:, [1, 2, 4, 5, 6]] >= 0.999999).all() and not (z[changed] == 0).any()
    if name.startswith("G"):
        assert not np.setdiff1d(old, target).size
    meta["fingerprints"][name] = digest(target)
    report["arms"][name] = dict(
        changed=int(changed.sum()),
        frames=int(changed.any(0).sum()),
        counts=np.bincount(z[changed].astype(int), minlength=8),
        progress_change_all=float(
            (r[:, 3] - s[old[changed], 3]).sum(dtype=float) / old.size
        ),
        target_hash=digest(target),
    )
for name in ["G3", "G4"]:
    l, r = b[name + "a"], b[name + "b"]
    op = l != r
    report["pairs"][name] = dict(
        different=int(op.sum()),
        frames=int(op.any(0).sum()),
        counts=np.bincount(z[op].astype(int), minlength=8),
        progress_delta=float((s[r[op], 3] - s[l[op], 3]).sum(dtype=float) / old.size),
    )
dest = ROOT / "branches"
dest.mkdir(exist_ok=False)
np.savez(dest / "targets.npz", **b)
meta["parent"] = meta["table"]
meta["table"] = sha(dest / "targets.npz")
dump(dest / "table.json", meta)
dump(ROOT / "dose.json", report)
print(report["pairs"])
