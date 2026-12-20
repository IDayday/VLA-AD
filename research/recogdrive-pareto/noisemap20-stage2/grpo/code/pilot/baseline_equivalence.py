"""Compare first requests and single trajectories with the preceding stage."""

from pathlib import Path
import numpy as np
import argparse
import json


def compare(stage, root):
    base = stage / "50" / "fresh" / "fresh.npz"
    stats = {}
    for arm, name in [
        ("HR", "D0hr"),
        ("B", "B"),
        ("D0", "D0"),
        ("VR", "VR"),
        ("A", "A"),
    ]:
        rows = []
        for j in range(2):
            if not j and name == "A":
                continue
            with np.load(root / "eval" / f"{arm}-0-{j}.npz") as now:
                f = stage / "transfer" / "50" / (name + ".npz") if j else base
                with np.load(f) as before:
                    if not j:
                        idx = before["names"].tolist().index(name)
                        parts = before["parts"]
                        use = (parts[:, 1] == 2) & (parts[:, 2] == 0)
                        ids = parts[use, 0]
                        z = before["choices"][idx, use]
                        p = before["plans"][idx, use]
                    else:
                        ids = before["ids"]
                        z = before["z"]
                        p = before["p"]
                    np.testing.assert_array_equal(ids, now["ids"])
                    np.testing.assert_array_equal(before["keys"], now["keys"])
                    np.testing.assert_array_equal(z, now["z"])
                    e = np.abs(p - now["plans"])
                    print(name, j, len(z), e.max(), np.unique(z).size)
                    assert e.max() < 1e-3
                    rows.append(
                        dict(
                            fold=j,
                            frames=len(z),
                            requests_changed=int((z != now["z"]).sum()),
                            calls=int(p.shape[0] * p.shape[1]),
                            max_abs=float(e.max()),
                            mean_abs=float(e.mean()),
                        )
                    )
        stats[arm] = rows
    (root / "baseline.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", type=Path)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    compare(a.stage, a.root)
