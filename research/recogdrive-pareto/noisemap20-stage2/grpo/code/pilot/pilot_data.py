"""A fixed nested training order, separate from the 2,048 selector frames."""
import hashlib
import os
import shutil
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

P1 = Path(os.environ["P1"])
NAV = Path(os.environ["NAV8"])
CACHE = Path(os.environ["GCACHE"])
ITEM = 2800 * 1536 * 2
TOKENS = np.load(NAV / "tokens.npy")
MAX_N = 64 * 192


def order():
    design = P1 / "design"
    split = np.load(design / "split.npy")
    group = np.load(design / "group.npy")
    train = np.flatnonzero(split == 0)
    held = np.flatnonzero(split == 1)
    assert len(train) == 85109 and not set(group[train]) & set(group[held])
    reserved = np.random.default_rng(1729).permutation(train)[:2048]
    ids = np.random.default_rng(901931).permutation(np.setdiff1d(train, reserved))[
        :MAX_N
    ]
    assert len(set(ids)) == MAX_N and not set(ids) & set(reserved)
    return ids


def stage():
    torch.set_num_threads(1)
    ids = order()
    sig = hashlib.sha256(TOKENS[ids].tobytes()).hexdigest()
    cache = CACHE / "stamp"
    if cache.exists():
        assert cache.read_text() == sig
    else:
        assert shutil.disk_usage(CACHE).free > ITEM * len(ids) + 24 * 2**30
        cache.write_text(sig)
    fd = os.open(CACHE / "vision.dat", os.O_RDWR | os.O_CREAT, 0o600)
    os.ftruncate(fd, len(ids) * ITEM)

    def mem(n, dtype, shape):
        return np.memmap(
            CACHE / n,
            mode="r+" if (CACHE / n).exists() else "w+",
            dtype=dtype,
            shape=shape,
        )

    small = mem("low.dat", "float32", (len(ids), 24))
    seen = mem("staged.dat", "u1", (len(ids),))

    def handle(j):
        t = str(TOKENS[ids[j]])
        path = Path(os.environ["TRAIN_FEATURES"]) / t[:2] / (t + ".pt")
        for retry in range(6):
            try:
                data = torch.load(path, map_location="cpu", weights_only=True)
                assert data["token"] == t
                break
            except OSError:
                if retry == 5:
                    raise
                time.sleep(1)
        f = data["features"]
        val = f["last_hidden_state"].contiguous()
        assert val.shape == (2800, 1536) and val.dtype == torch.bfloat16
        row = torch.cat(
            [
                f[k].flatten()
                for k in [
                    "history_trajectory",
                    "high_command_one_hot",
                    "status_feature",
                ]
            ]
        ).float()
        assert row.shape == (24,) and torch.isfinite(row).all()
        assert (
            os.pwrite(
                fd, memoryview(val.view(torch.uint16).numpy()).cast("B"), int(j) * ITEM
            )
            == ITEM
        )
        small[j] = row.numpy()
        return j

    t = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as executor:
        for k, j in enumerate(executor.map(handle, np.flatnonzero(seen == 0)), 1):
            seen[j] = 1
            if k in [2, 64, 256] or k % 512 == 0:
                assert shutil.disk_usage(CACHE).free > 18 * 2**30
                print(k, seen.sum(), round(time.monotonic() - t, 2), flush=True)
    os.fsync(fd)
    os.close(fd)
    seen.flush()
    small.flush()
    assert seen.all()
    print("complete", sig)


class Reader:
    def __init__(self):
        self.order = order()
        assert (CACHE / "stamp").read_text() == hashlib.sha256(
            TOKENS[self.order].tobytes()
        ).hexdigest()
        self.seen = np.memmap(
            CACHE / "staged.dat", mode="r", dtype="u1", shape=(MAX_N,)
        )
        self.small = np.memmap(
            CACHE / "low.dat", mode="c", dtype="float32", shape=(MAX_N, 24)
        )
        self.vision = np.memmap(
            CACHE / "vision.dat", mode="c", dtype=np.uint16, shape=(MAX_N, 2800, 1536)
        )

    def read(self, j, n=2):
        assert self.seen[j : j + n].all() and j + n <= MAX_N
        s = torch.from_numpy(np.array(self.small[j : j + n]))
        h = torch.from_numpy(np.array(self.vision[j : j + n])).view(torch.bfloat16)
        return dict(
            last_hidden_state=h,
            history_trajectory=s[:, :12].reshape(n, 4, 3),
            high_command_one_hot=s[:, 12:16],
            status_feature=s[:, 16:],
            valid_len=torch.full((n,), 2800, dtype=torch.long),
        )


if __name__ == "__main__":
    stage()
