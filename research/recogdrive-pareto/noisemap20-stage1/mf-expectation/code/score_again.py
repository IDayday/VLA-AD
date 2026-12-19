"""Re-score every stored repeated query with the original V1 implementation."""
import argparse, os, time
import multiprocessing as mp
from pathlib import Path
import numpy as np
from full_reference import online, digest, load, write, audit


def run(root, names, workers, fold):
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    t = time.monotonic()
    hashes = dict(
        scenes=online.preload(fold),
        script=digest(Path(__file__)),
        replay=digest(Path(online.replay.__file__)),
    )
    with mp.get_context("fork").Pool(workers, initializer=online.replay.init) as pool:
        for name in names:
            file = root / name / (fold + ".npz")
            info = load(file.with_suffix(".json"))
            assert (
                digest(file) == info["file"]
                and info["replay"]["sha"] == hashes["scenes"]
            )
            n = info["frames"]
            with np.load(file, allow_pickle=False) as arr:
                p = arr["plan"].reshape(n, 256, 8, 3)
                o = arr["score"].reshape(n, 256, 9)
            out = audit(pool, [(i, i, p[i], o[i]) for i in range(n)])
            assert (
                out["calls"] == info["calls"]
                and not out["bad"]
                and max(out["max_abs"]) < 1.0e-6
            )
            out.update(file=info["file"], fold=fold, hashes=hashes)
            write(file.with_suffix(".original.json"), out)
            print(
                fold,
                name,
                round(time.monotonic() - t, 2),
                out["counts"],
                max(out["max_abs"]),
                flush=True,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("names", nargs="+")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    for f in ["cal", "eval"]:
        run(a.root, a.names, a.workers, f)
