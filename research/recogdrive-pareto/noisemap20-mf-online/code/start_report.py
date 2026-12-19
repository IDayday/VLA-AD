"""Read back the private launch. Exports no per-scene rows."""
from pathlib import Path
import os, sys, json, hashlib, numpy as np

src = Path(os.environ["O"])
run = src / "fixed"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def block(file):
    with np.load(file, allow_pickle=False) as d:
        assert np.array_equal(d["after"][:-1], d["before"][1:])
        assert np.isfinite(d["plan"]).all()
        np.testing.assert_allclose(
            d["iw"], np.exp(d["log_target"] - d["log_marginal"]), rtol=1e-12
        )
        assert np.isin(d["score"][..., 7], [0, 1]).all()
        np.testing.assert_array_equal(
            (d["score"][..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1), d["score"][..., 7]
        )
        np.testing.assert_array_equal(d["after"], d["before"] + 0.1 * d["grad"])
        np.testing.assert_allclose(d["q"].sum(-1), 1.0)
        np.testing.assert_allclose(d["p"].sum(-1), 1.0)
        assert (d["qslot"] > 0).all() and (d["qslot"] <= 1 + 1e-8).all()
        assert (d["z"][:, 3] == np.repeat(np.arange(8), 2)).all()
        assert np.array_equal(d["idx"].shape, (25, 16))
        checks = d["check"]
        t = read(file.with_suffix(".json"))
        assert digest(file) == t["file"]
        return dict(
            **t,
            raw_queries=d["z"].size,
            score_rows=d["score"][..., 0].size,
            checks=checks[..., :4].sum((0, 1)).astype(int).tolist(),
            scalar_max_abs=float(checks[..., 4].max()),
            zero_scores=int((d["score"][..., 0] == 0).sum()),
            times=d["seconds"].sum(0).tolist(),
        )


def main(out):
    folds = {f: read(src / (f + ".json")) for f in ["train", "cal", "eval"]}
    bench = read(src / "replay-bench.json")
    probe = read(src / "probeA/10007/complete.json")
    config = read(run / "config.json")
    info = read(run / "score-meta.json")
    assert info["sha"] == bench["meta"]["sha"]
    blocks = [block(run / "19" / f"b{i:04d}-{i+24:04d}.npz") for i in (1, 26)]
    summary = dict(
        context=folds,
        benchmark=bench,
        probe=probe,
        specification=config,
        score=info,
        math=read(run / "math.json"),
        rescoring=read(src / "first-score.json"),
        trained_seed19_first50=blocks,
    )
    out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
