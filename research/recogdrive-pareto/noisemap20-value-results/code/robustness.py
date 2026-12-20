"""Post-lock stress check on the last 16 independent table keys, not another data split."""
from results import *

a = np.load(ROOT / "pool/D0/scored.npz")
z = np.load(ROOT / "routes.npz")
np.testing.assert_array_equal(ids, a["row"][128:])
ii = z["row"].argsort()[np.searchsorted(np.sort(z["row"]), ids)]
np.testing.assert_array_equal(z["row"][ii], ids)
r = {k: z[k][ii] for k in z.files if k not in ("sha", "row")}
y = a["y"][128:, 32:]
observed = {k: select(y, v) for k, v in r.items()}
report = dict(
    levels={k: ci(x, logs) for k, x in observed.items()},
    comparisons={},
    keys=a["keys"][32:].tolist(),
)
for k in r:
    if k == "D0":
        continue
    for base in (
        ["D0", "H2", "FullFP", "V1_matched", "V2_matched", "FullFP_matched"]
        if k == "V3"
        else ["D0"]
    ):
        cell = pairs(observed[k], observed[base], r[k] != r[base])
        d = change(observed[k], observed[base])
        cell["S_per_key"] = groups(dict(enumerate(d["S"].T)), logs).mean(0) * 100
        cell["lost_raw"] = int(
            ((observed[base]["F"] > 0) & (observed[k]["F"] == 0)).sum()
        )
        cell["switched_trials"] = int((r[k] != r[base]).sum() * 16)
        report["comparisons"][k + "-" + base] = cell
        if k == "V3":
            print(
                base,
                cell["delta"]["S"],
                cell["delta"]["F"],
                cell["lost_raw"],
                cell["protection"],
            )
dump(ROOT / "robust.json", report)
