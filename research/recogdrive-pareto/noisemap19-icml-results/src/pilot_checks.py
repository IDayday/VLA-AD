"""Audit temporal coupling and actual sampler dispersion, aggregate only."""

from fit_ic import *

rr = get(X / "samples.json")["pilot"]
a = join([dict(np.load(f)) for f in sorted((X / "cross/pilot").glob("??.npz"))], rr)
n = len(rr)
assert np.array_equal(raw(rr, "cross", 31100), a["raw"].reshape(n, 96, 6, 24))
assert np.array_equal(a["raw"][:, :, 1:].clip(-1, 1), a["clip"])
v = a["raw"].reshape(n, 6, 2, 2, 2, 2, 6, 24)
for i in range(6):
    x = v[:, i]
    assert np.all(x[..., :i, :] == x[:, :, :1, :1, :1, :i, :])
    assert np.all(x[..., i, :] == x[:, :, :, :, :1, i, :])
    assert np.all(x[..., i + 1 :, :] == x[:, :, :, :1, :, i + 1 :, :])
    assert (x[:, :, 0, :, :, i, 0] != x[:, :, 1, :, :, i, 0]).all()
    known = np.maximum(0, a["native"])
assert (known < 0.001).all()
clip = a["clip"].reshape(n, 96, 5, 24)
# Empirical variance of the state within each scene, not hidden-layer model variance.
row = dict(
    n=n,
    logs=len(logs(rr)[0]),
    native_max=known.max(),
    recomputed_frames=(a["error"][:, 0] >= 0).sum(),
    abs_err=a["error"].max(),
    sd=a["sd"].astype(float).mean((0, 1, 3)),
    sat=(abs(clip) == 1).mean((0, 1, 3)),
    variance=a["inputs"].var(1).mean((0, 2)),
    pilot_pdms=a["score"][..., 0].mean(),
    pilot_F=ok(a["score"]).mean(),
    streams_digest=digest([int(r["idx"]) + 31100000000 for r in rr]),
)
T = np.load(X / "diag.npz")["pdms_T"]
row["T4_minus_T0"] = bootstrap(rr)(T[:, 4] - T[:, 0], np.ones(n, bool))
dump(X / "pilot_checks.json", row)
print(row)
