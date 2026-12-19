"""Check anonymous deployment results, optionally against the private P2 run."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV = "738ac91138bf033e0a7de312310fd1f1d946478b"
SHA = "0d780bdf95253e08ad2a0048bcdfe984108f048a60961f9c1cc21dca1844becc"


def require(value, name):
    if not value:
        raise ValueError(name)


def measure(root):
    import numpy as np

    report = json.loads((root / "cal-search.json").read_text())
    ids = (root / "cal.txt").read_text().splitlines()
    require(
        len(set(ids)) == len(ids) == report["scenes"] == report["logs"] == 2,
        "selection",
    )
    require(report["source"] == "ManeuverFlow", "source")
    rows = []
    for seed in report["seeds"]:
        folder = root / f"cal-mf-{seed}"
        m = json.loads((folder / "manifest.json").read_text())
        require((m["seed"], m["scenes"], m["repeats"]) == (seed, 2, 16), "manifest")
        require((m["revision"], m["checkpoint_sha256"]) == (REV, SHA), "source hash")
        with np.load(root / f"cal-{seed}.npz", allow_pickle=False) as data:
            require(
                data["token"].tolist() == ids and int(data["seed"]) == seed,
                "paired order",
            )
            require(data["source"].item() == report["source"], "bank source")
            for name in ["F", "NC", "label", "PDMS"]:
                v = data[name]
                require(v.shape == (2, 8, 16) and np.isfinite(v).all(), name)
            for i, token in enumerate(ids):
                with np.load(folder / (token + ".npz"), allow_pickle=False) as export:
                    require(
                        export["p"].shape == (8, 16, 8, 3)
                        and np.isfinite(export["p"]).all(),
                        "plans",
                    )
                    np.testing.assert_array_equal(export["pi"], data["pi"][i])
                    require(
                        int(export["seed"]) == seed and export["token"].item() == token,
                        "export",
                    )
            rows.append(
                dict(
                    seed=seed,
                    slots=data["PDMS"].size,
                    zero_pdms=int((data["PDMS"] == 0).sum()),
                    official_base_max_abs=m["official_base_max_abs"],
                    single_vs_pool_max_abs=m["single_vs_pool_max_abs"],
                )
            )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--private", type=Path)
    p.add_argument("--checkpoint", type=Path)
    args = p.parse_args()
    for line in (HERE / "files.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    result = json.loads((HERE / "validation.json").read_text())
    require(result["upstream"] == REV and result["checkpoint_sha256"] == SHA, "version")
    require(
        len(result["prior"]) == 8
        and sum(result["prior"]) == result["prior_frames"] == 85109,
        "prior",
    )
    require(result["tests_passed"] == 116, "tests")
    for run, expected in zip(result["navtest"], (1, 3, 1), strict=True):
        require(
            run["succeeded"] == expected
            and run["failed"] == 0
            and 0 <= run["mean"] <= 1,
            "navtest",
        )
    rows = result["cal"]
    require([row["seed"] for row in rows] == [239, 91, 137], "seeds")
    for r in rows:
        require(
            r["slots"] == 2 * 8 * 16 and 0 <= r["zero_pdms"] <= r["slots"], "coverage"
        )
        require(
            r["official_base_max_abs"] == 0 and 0 <= r["single_vs_pool_max_abs"] < 1e-3,
            "parity",
        )
    require(sum(r["slots"] for r in rows) == result["scored"] == 768, "total")
    if args.private:
        require(measure(args.private) == rows, "private audit")
    if args.checkpoint:
        with args.checkpoint.open("rb") as f:
            h = hashlib.sha256()
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
            require(
                f.tell() == result["checkpoint_bytes"] and h.hexdigest() == SHA,
                "checkpoint",
            )
    print("Verified deployment summary, 2 scenes x 3 seeds x 128 candidates.")


if __name__ == "__main__":
    main()
