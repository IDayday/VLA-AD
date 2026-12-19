"""Independent providers must agree on fold, keys, order, models and frozen inputs before scoring."""
import argparse
import json
from pathlib import Path
import numpy as np
import one

PRIMARY = ("D0", "B", "D0hr", "D10", "D10hr", "V", "VR")
EXTRA = ("High", "FullR", "FullFP", "HighR", "HighFP")


def merge(root, extra=False):
    names = PRIMARY + (EXTRA if extra else ())
    target = root / ("extended" if extra else "fresh")
    target.mkdir(exist_ok=True)
    mapping = {}
    for name in names:
        with np.load(root / "units" / name / "fresh.npz", allow_pickle=False) as raw:
            d = dict(raw)
        assert d["names"].tolist() == [name] and d["plans"].shape == (1, 512, 4, 8, 3)
        np.testing.assert_array_equal(d["keys"], one.KEYS)
        assert d["choices"].shape == (1, 512) and np.isfinite(d["plans"]).all()
        if name == "B":
            assert (d["choices"] == -1).all()
        else:
            assert np.isin(d["choices"], np.arange(8)).all()
        s = d["sha"].item()
        assert len(s) == 64
        if name in ("D0hr", "D10hr"):
            arm = name[:-2]
            assert (
                s
                == json.loads(
                    (root / (arm + "-swap.log")).read_text().splitlines()[-1]
                )["evaluation_sha256"]
            )
        if name in ("VR", "V"):
            objective = "R" if name == "VR" else "PDMS"
            assert (
                s
                == json.loads(
                    (root / "fit-2048" / (objective + ".log"))
                    .read_text()
                    .splitlines()[-1]
                )["checkpoint_sha"]
            )
        if mapping:
            for k in ["parts", "keys", "tokens"]:
                np.testing.assert_array_equal(d[k], mapping["D0"][k])
        mapping[name] = d
    assert len({mapping[k]["sha"].item() for k in PRIMARY}) == len(PRIMARY)
    np.testing.assert_array_equal(
        mapping["D0hr"]["choices"], mapping["D10hr"]["choices"]
    )
    if extra:
        np.testing.assert_array_equal(
            mapping["D0hr"]["choices"], mapping["High"]["choices"]
        )
        for k in EXTRA[1:]:
            assert (
                mapping[k]["sha"].item()
                == mapping["High" if k.startswith("High") else "D0"]["sha"].item()
            )
    checks = {}
    for group in [
        ["D0", "D0hr", "V", "VR", "FullR", "FullFP"],
        ["D10", "D10hr"],
        ["High", "HighR", "HighFP"],
    ]:
        for j, a in enumerate(group):
            for b in group[:j]:
                if not (a in mapping and b in mapping):
                    continue
                x, y = mapping[a], mapping[b]
                mask = x["choices"] == y["choices"]
                err = float(abs(x["plans"][mask] - y["plans"][mask]).max(initial=0))
                assert err < 1e-5, (a, b, err)
                checks[a + "_" + b] = dict(shared=int(mask.sum()), max_error=err)
    data = {
        k: (
            v
            if k in ("parts", "keys", "tokens")
            else np.concatenate([q[k] for q in mapping.values()])
        )
        for k, v in mapping["D0"].items()
    }
    path = target / "fresh.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as previous:
            for k in data:
                np.testing.assert_array_equal(previous[k], data[k])
    else:
        with path.open("xb") as stream:
            np.savez(stream, **data)
    summary = dict(
        models=names,
        keys=list(one.KEYS),
        frames=512,
        single_calls=512 * 4 * len(names),
        checks=checks,
    )
    (target / "checks.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary["single_calls"], max(t["max_error"] for t in checks.values()))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("--extra", action="store_true")
    merge(**vars(a.parse_args()))
