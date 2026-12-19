"""Task quality and control separate. Use a shared deployed key for each C2 comparison."""
from summary8 import *


def evaluate():
    rows = cache8.load("eval")
    mf.prepare(rows)
    support = np.stack([r["support"] for r in rows])
    nat = np.array([r["natural"] for r in rows])
    logs = np.array([r["log"] for r in rows])
    entries = []
    for seed in (19, 37, 71):
        folder = deck("repeat", seed, 91)

        def load(arm):
            return np.load(folder / arm / "trace.npy")[:, 0, :]

        base = load("c2")
        old = (base[:, 3] > 0) & (base[:, 4] >= 0.9)
        for arm in mf.ARMS:
            req, got, plan, f, s, nc = load(arm).T
            ach = (f > 0) & (s >= 0.9)
            known = support[np.arange(len(req)), req.astype(int)]
            for layer, mask in [("natural", nat), ("turn_only", ~nat)]:
                for group, g in [
                    ("all", mask),
                    ("seen", mask & known),
                    ("unseen", mask & ~known),
                ]:
                    r = dict(
                        seed=seed,
                        arm=arm,
                        layer=layer,
                        group=group,
                        n=g.sum(),
                        logs=len(set(logs[g])),
                    )
                    for k, v in dict(
                        PDMS=s,
                        F=f,
                        NC=nc,
                        old=old,
                        achieved=ach,
                        kept=old & ach,
                        kept_label=old & ach & (got == base[:, 1]),
                        lost=old & ~ach,
                        new=ach & ~old,
                        plan_match=req == plan,
                        tracked_match=req == got,
                        matched=(req == got) & (f > 0),
                        failed_despite_match=(req == got) & (f == 0),
                        changed=plan != got,
                    ).items():
                        r[k] = aggregate(v[g], logs[g])["mean"]
                    entries.append(r)
    save_csv("retention", entries)


if __name__ == "__main__":
    evaluate()
