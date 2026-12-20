"""Apply original parity limits. Keep the original and width-controlled reports side by side."""

import argparse
from pathlib import Path
import numpy as np
from guide_pairs import paired
from primary import root, read, save


def run(dest, e):
    paths = [root / f"guide{e}{s}" for s in ("", "-width")]
    early, wide = [read(d / "guidance.json") for d in paths]
    assert wide["parity"]["execution_changes"] == wide["parity"]["F_changes"] == 0
    assert (
        wide["parity"]["PDMS_max"] < 1e-5
        and wide["parity"]["plan_coordinate_max"] < 0.002
    )
    score = []
    ref = read(root / f"curves/{e}/D10-19/report.json")
    assert set(ref) == set(wide["layers"])
    for k in ref:
        rec = wide["layers"][k]["1"]
        for m in ["F", "PDMS", "NC", "progress"]:
            np.testing.assert_allclose(
                rec["solo"][m], ref[k]["solo"][m], atol=1e-6, rtol=0
            )
        for m in ("both_correct", "unchanged_feasible", "changed_wrong", "any_failure"):
            np.testing.assert_allclose(
                rec["control"]["paired"][m], ref[k]["control"]["paired"][m]
            )
    for j in range(512):
        with (
            np.load(paths[0] / f"score{j}.npz") as a,
            np.load(paths[1] / f"score{j}.npz") as b,
        ):
            assert all(a[c] == b[c] for c in ("i", "fold", "turn"))
            score.append(
                np.stack(
                    [
                        abs(a["s"][..., 0] - b["s"][..., 0]),
                        a["y"] != b["y"],
                        a["f"] != b["f"],
                    ],
                    -1,
                )
            )
    ds, dy, df = np.moveaxis(np.stack(score), -1, 0)
    changes = {}
    for name, k in [("all", slice(None)), ("w1", 2)]:
        x = ds[:, k]
        changes[name] = dict(
            n=int(x.size),
            max=float(x.max()),
            mean=float(x.mean()),
            above_tol=int((x >= 1e-5).sum()),
            execution_changes=int(dy[:, k].sum()),
            F_changes=int(df[:, k].sum()),
        )
    save(
        dest,
        "guide-width",
        dict(normal=early["parity"], padded=wide["parity"], effect=changes),
    )
    save(dest, "guidance-original", early)
    save(dest, "guide-paired-original", paired(e))
    save(dest, "guidance", wide)
    save(dest, "guide-paired", paired(str(e) + "-width"))
    print(changes, wide["parity"])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("dest", type=Path)
    a.add_argument("epoch", type=int)
    v = a.parse_args()
    run(v.dest, v.epoch)
