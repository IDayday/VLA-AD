"""Offline validation of contrasts, matched evidence, resampling and count bounds."""
import json, math
from pathlib import Path

root = Path(__file__).resolve().parent
d = json.loads((root / "aggregate.json").read_bytes())
assert (
    d["frames"] == sum(d["log_sizes"]) == 304 and len(d["log_sizes"]) == d["logs"] == 5
)


def diff(c, a, b):
    assert a.keys() == b.keys() == c.keys()
    for k, x in c.items():
        assert abs(x[0] - a[k][0] + b[k][0]) < 2e-6, k


for key in (
    "P1_single",
    "P1_control",
    "P2_readout",
    "P2_router",
    "P1_contrasts",
    "P2_contrasts",
):
    for stats in d[key].values():
        for row in stats.values():
            p, lo, hi, l, h, a, b = row
            assert all(math.isfinite(x) for x in row)
            assert (
                lo <= hi and l - 1e-6 <= p <= h + 1e-6 and min(a, b) >= 0 and a + b <= 5
            )
        if not key.endswith("contrasts"):
            assert stats["R"][0] <= min(stats["F"][0], stats["PDMS"][0]) + 1e-6
            if "matched90" in stats:
                assert stats["matched90"][0] <= stats["FH"][0] + 1e-6
a, c, b = d["P1_single"], d["P1_control"], d["P1_contrasts"]
for n in c:
    diff(b["H3-FullFP_" + n], a[n + "_H3"], a[n + "_FullFP"])
for n, m in [("G2", "G1"), ("G1", "G0"), ("G2", "G0")]:
    diff(b[n + "-" + m + "_all"], c[n], c[m])
    for r in ("FullFP", "H3"):
        diff(b[n + "-" + m + "_" + r], a[n + "_" + r], a[m + "_" + r])
diff(b["total"], a["G2_H3"], a["G0_FullFP"])
diff(b["interaction"], b["H3-FullFP_G2"], b["H3-FullFP_G0"])
diff(b["selection"], b["total"], b["generation"])
a, c, b = d["P2_router"], d["P2_readout"], d["P2_contrasts"]
for n in ("D0", "neg"):
    meta = json.loads((root / f"confirmed-{n}.json").read_bytes())
    assert meta["raw"]["calls"] == meta["compact"]["calls"] == 304 * 256
    assert meta["raw"]["any_difference"] == 0 and meta["compact"]["max_abs"] < 1e-9
    for k in ("F_changes", "execution_changes", "pass_80_changes", "pass_90_changes"):
        assert not meta["compact"][k]
for k, v in b.items():
    if k.startswith("interaction_"):
        s = "_" + k[12:] + "_balanced-iid"
        diff(v, b["D0" + s], b["neg" + s])
    else:
        u, w = k.split("-")
        n, mode, arm = u.split("_")
        if u in a:
            diff(v, a[u], a[n + "_" + mode + "_" + w])
        else:
            diff(
                v,
                c[u],
                a[n + "_top1_start"] if w == "start" else c[n + "_" + mode + "_" + w],
            )
print("PASS 304 frames, 5 source logs, all selection and learning contrasts")
