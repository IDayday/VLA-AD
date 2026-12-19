"""Local numeric IPC separating the TF and V1 installations."""
import json, os, time, subprocess
from pathlib import Path
from multiprocessing import Pipe
import numpy as np


class Replay:
    def __init__(self, fold, n=7):
        a, b = Pipe()
        self.pipe = a
        env = dict(
            os.environ,
            PYTHONPATH=os.environ["SCORE_PATH"],
            CUDA_VISIBLE_DEVICES="",
            NAVSIM_DEVKIT_ROOT=os.environ["SCORE_VLA"],
        )
        self.job = subprocess.Popen(
            [
                os.environ["SCORE_PYTHON"],
                "-Bu",
                str(Path(__file__).with_name("online_score.py")),
                fold,
                str(b.fileno()),
                str(n),
            ],
            env=env,
            pass_fds=(b.fileno(),),
        )
        b.close()
        self.meta = None
        self.fold = fold

    def ready(self):
        if self.meta is None:
            self.meta = json.loads(self.pipe.recv_bytes())
            assert self.meta["fold"] == self.fold
            print("V1 ready", self.meta, flush=True)
        return self.meta

    def __call__(self, ids, plans):
        self.ready()
        a = self.pipe
        assert len(ids) == len(plans) and plans.ndim == 4 and plans.shape[2:] == (8, 3)
        a.send_bytes(np.asarray(ids, dtype=np.int64).tobytes())
        a.send_bytes(np.asarray(plans, dtype=np.float32).tobytes())
        m = np.frombuffer(a.recv_bytes(), dtype=np.float64).reshape(*plans.shape[:2], 9)
        checks = np.frombuffer(a.recv_bytes(), dtype=np.float64).reshape(len(ids), 5)
        return m, checks

    def close(self):
        try:
            self.pipe.send_bytes(b"")
        except (OSError, EOFError):
            pass
        self.pipe.close()
        exitcode = self.job.wait()
        if exitcode:
            raise RuntimeError("V1 scoring process exited with status %s" % exitcode)

    def __enter__(self):
        return self

    def __exit__(self, kind, val, tb):
        self.close()


def bench():
    b = Path(os.environ["BANK"])
    ids = (b / "train.txt").read_text().splitlines()
    files = list((b / "train-parts").glob("*/mf-91/*.npz"))
    by = {k.stem: k for k in files}
    assert set(ids) == set(by)
    bank = dict(np.load(b / "train-91.npz", allow_pickle=False))
    hist = []
    with Replay("train") as sc:
        plans = []
        for t in ids[:192]:
            with np.load(by[t]) as d:
                plans.append(d["p"].reshape(128, 8, 3))
        plans = np.stack(plans)
        sc.ready()
        for n in [64, 64, 64, 64, 64, 64, 128, 128, 128, 128, 128, 128]:
            a = time.monotonic()
            ix = np.arange(len(hist) * 16, len(hist) * 16 + 16)
            r, c = sc(ix, plans[ix, :n])
            wall = time.monotonic() - a
            for key, j in [("PDMS", 0), ("NC", 1), ("F", 7), ("label", 8)]:
                np.testing.assert_allclose(
                    bank[key][ix].reshape(16, 128)[:, :n], r[..., j], atol=1.0e-6
                )
            hist.append(
                dict(
                    n=n,
                    wall=wall,
                    counts=c[:, :4].sum(0).tolist(),
                    err=float(c[:, 4].max()),
                )
            )
            print(hist[-1], flush=True)
        Path(os.environ["O"], "replay-bench.json").write_text(
            json.dumps(dict(meta=sc.meta, windows=hist), indent=2)
        )


if __name__ == "__main__":
    bench()
