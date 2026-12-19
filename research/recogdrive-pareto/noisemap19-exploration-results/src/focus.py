"""Only the focal coefficients. Full gradient rows include the partner as required by the 32-slot loss."""
from protocol import *
from cache_audit import modes
from signals import coefficients

p = np.load(W / "perms.npz")
ix = p["p"]
lab = p["lab"]
logs = []
rows = []
for i in range(64):
    with np.load(W / "credit" / f"{i:02}.npz") as a:
        for pos in [0, 1]:
            j = 2 * i + pos
            logs.append((a["adv"][pos], a["stats"][pos]))
for h, mode in enumerate(modes):
    records = []
    for j, (a, q) in enumerate(logs):
        labels = lab[j][ix[j, h]]
        v = a[h, :, j % 2]
        part = coefficients(v, labels)
        r = {k: np.linalg.norm(t) for k, t in part.items()}
        for name in ["S", "L"]:
            r[name + "_positive"] = np.count_nonzero((labels == name) & (v > 0))
            r[name + "_slots"] = (labels == name).sum()
        records.append(r)
    for text, b in [("all", np.ones(len(lab), bool)), ("change", p["manip"])]:
        vals = [r for r, u in zip(records, b) if u]
        rows.append(
            dict(
                arm=mode,
                layer=text,
                **{
                    k: (np.sum if k.endswith(("slots", "positive")) else np.mean)(
                        [v[k] for v in vals]
                    )
                    for k in vals[0]
                },
            )
        )
assert rows[4]["SL"] == 0 and rows[5]["SL"] == 0
csvwrite(out / "focus.csv", rows)
