"""Estimate concave cumulative hit curves from repeated independent tapes on OOF rows."""
from schedule import *


def isotonic(d):
    blocks = []
    for i in d:
        blocks.append([i, 1])
        while (
            len(blocks) > 1
            and blocks[-2][0] / blocks[-2][1] < blocks[-1][0] / blocks[-1][1]
        ):
            b = blocks.pop()
            blocks[-1][0] += b[0]
            blocks[-1][1] += b[1]
    return [float(s / n) for s, n in blocks for _ in range(n)]


cfg = read(release / "calibration.json")
model = cfg["model"]
probs = []
curves = []
for f in range(8):
    d = np.load(work / f"crossfit-{f}" / "held.npz")
    probs.extend([rates(pi, model)[k] for pi, k in zip(d["prob"], d["selected"])])
    curves.extend(d["curve"])
p = np.array(probs)
c = np.stack(curves)
table = []
for take in [(p >= 0.10) & (p < 0.20), p >= 0.2]:
    assert take.sum() >= 50
    m = c[take].mean(0)
    delta = isotonic(np.diff(m, prepend=0.0))
    assert np.isclose(sum(delta), m[-1])
    table.append(dict(n=take.sum(), counts=c[take].sum(0), marginal=delta))
q = np.load(work / "shards/pilot-19.43/c2/eval.npz")["prob"]
vs = np.stack([rates(v, model) for v in q])
hist = {
    str(k): np.bincount((vs >= k).sum(1), minlength=9) for k in [0.05, 0.1, 0.15, 0.2]
}


def counts(a):
    return np.bincount(a, minlength=8)


diff = [
    np.abs(counts(empirical(v, model, table)) - counts(quota(v, model)[0])).sum() / 2
    for v in q
]
write(
    release / "marginal.json",
    dict(table=table, eligible_dev_hist=hist, mean_slot_change=np.mean(diff)),
)
print(table, hist, np.mean(diff))
