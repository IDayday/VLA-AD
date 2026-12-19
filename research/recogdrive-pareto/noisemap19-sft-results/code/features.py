"""Node-local bit-preserving copy of frozen Stage 1 features for repeated DDP reads."""
import os, time, shutil, json, multiprocessing as mp, hashlib
from pathlib import Path
import numpy as np
import torch

BASE = Path(os.environ["FEATURE_LOCAL"])
SOURCE = Path(os.environ["TRAIN_FEATURES"])
T = np.load(Path(os.environ["NAV8"]) / "tokens.npy")
B = len(T)
ITEM = 2800 * 1536 * 2


def handle(i):
    t = str(T[i])
    for attempt in range(5):
        try:
            d = torch.load(
                SOURCE / t[:2] / (t + ".pt"), map_location="cpu", weights_only=True
            )
            break
        except OSError:
            if attempt == 4:
                raise
            time.sleep(1)
    assert d["token"] == t
    a = d["features"]
    x = a["last_hidden_state"]
    small = torch.cat(
        [
            a[k].reshape(-1)
            for k in ["history_trajectory", "high_command_one_hot", "status_feature"]
        ]
    )
    assert small.shape == (24,) and torch.isfinite(small).all()
    assert x.shape == (2800, 1536) and x.dtype == torch.bfloat16
    assert (
        os.pwrite(
            fd,
            memoryview(x.contiguous().view(torch.uint16).numpy()).cast("B"),
            i * ITEM,
        )
        == ITEM
    )
    scalars[i] = small.float().numpy()
    return i


if __name__ == "__main__":
    torch.set_num_threads(1)
    BASE.mkdir(exist_ok=True)
    digest = hashlib.sha256(T.tobytes()).hexdigest()
    signature = BASE / "signature"
    if signature.exists():
        assert signature.read_text() == digest
    else:
        assert shutil.disk_usage(BASE).free > B * ITEM + 30 * 2**30
        signature.write_text(digest)
    fd = os.open(BASE / "vision.dat", os.O_RDWR | os.O_CREAT, 0o600)
    os.ftruncate(fd, B * ITEM)
    scalars = np.memmap(
        BASE / "small.dat",
        "float32",
        mode="r+" if (BASE / "small.dat").exists() else "w+",
        shape=(B, 24),
    )
    marks = BASE / "done.dat"
    done = np.memmap(marks, "uint8", mode="r+" if marks.exists() else "w+", shape=B)
    start = time.time()
    with mp.get_context("fork").Pool(28) as pool:
        for n, i in enumerate(
            pool.imap_unordered(
                handle, np.flatnonzero(done == 0).tolist(), chunksize=4
            ),
            1,
        ):
            done[i] = 1
            if n in (1, 64, 256) or n % 1024 == 0:
                print(n, done.sum(), B, round(time.time() - start, 1), flush=True)
    os.fsync(fd)
    scalars.flush()
    done.flush()
    assert done.all()
    (BASE / "complete").write_text(digest)
    print("complete", B, round(time.time() - start, 1))
