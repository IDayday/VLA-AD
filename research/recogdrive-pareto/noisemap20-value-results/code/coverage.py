"""Audit the forced interface and deterministic selected labels on identical 64 draws."""
from stats20 import *

d = np.load(ROOT / "pool/D0/scored.npz")
e = np.load(ROOT / "extension/pool/D0/scored.npz")
r = np.load(ROOT / "routes.npz")
assert d["sha"] == e["sha"]
np.testing.assert_array_equal(d["row"], e["row"])
np.testing.assert_allclose(d["pi"], e["pi"], atol=1e-6)
np.testing.assert_array_equal(np.r_[d["keys"], e["keys"]], np.arange(715200, 715264))
ids = d["row"][128:]
ix = np.argsort(r["row"])[np.searchsorted(np.sort(r["row"]), ids)]
np.testing.assert_array_equal(r["row"][ix], ids)
g = GROUP[ids]
n = len(ids)
y = np.concatenate((d["y"][128:], e["y"][128:]), axis=1)
assert y.shape == (256, 64, 8, 9)


def metric(table, z):
    a = table[np.arange(n)[:, None], np.arange(64), z]
    f = a[..., 7]
    label = a[..., 8]

    def counts(mask):
        return (((label[..., None] == np.arange(8)) & mask[..., None]).any(1)).sum(1)

    w = (f > 0) & (label == z)
    t = ci(
        dict(
            F=f,
            W=w,
            S=a[..., 0],
            WS=w * a[..., 0],
            any_w=w.any(1),
            W90=w & (a[..., 0] >= 0.9),
            R=f * a[..., 0],
        ),
        g,
    )
    t.update(ci(dict(feasible_classes=counts(f > 0), called_classes=counts(w)), g, 1))
    return t


out = {
    "rows": n,
    "keys": 64,
    "rotation": metric(y, np.broadcast_to(np.arange(64) % 8, (n, 64))),
    "usage": {},
}
for name in r.files:
    if name in ("row", "sha"):
        continue
    out["usage"][name] = metric(y, np.broadcast_to(r[name][ix, None], (n, 64)))
forced = {}
for k in range(8):
    forced[str(k)] = metric(y, np.full((n, 64), k))
out.update(forced=forced, table_digest=hashlib.sha256(y.tobytes()).hexdigest())
dump(ROOT / "coverage.json", out)
print(out["rotation"]["feasible_classes"], out["usage"]["V3"]["feasible_classes"])
