"""Optional reverse order readers. Use independent staging names before atomic publication."""

import collect26 as c
from base26 import W
import os, time
import numpy as np
import base26 as b
from multiprocessing import get_context


def save2(f, **kw):
    p = f.with_suffix(".reverse")
    with p.open("wb") as fd:
        np.savez_compressed(fd, **kw)
    if not f.exists():
        p.replace(f)
    else:
        p.unlink()


def work(k):
    if (W / "existing" / f"{k:05}.npz").exists():
        return k
    return c.block(k)


if __name__ == "__main__":
    c.setup()
    c.save = save2
    print("loaded", time.ctime())
    with get_context("fork").Pool(int(os.getenv("NREVERSE", "14"))) as pool:
        for j, k in enumerate(pool.imap_unordered(work, reversed(list(range(0, len(b.segments), 24))))):
            if j % 24 == 0:
                print(j, k, time.ctime(), flush=True)
    print("complete", time.ctime())
