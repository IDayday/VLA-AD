"""Independently replay generated plans and periodic references with the original V1 polygon query."""

from core import *
import local_score
from multiprocessing import get_context


def audit(k):
    read = W / "selected" / f"{k:05}.npz"
    with np.load(io.BytesIO(raw(read))) as z:
        rows = z["row"]
        kind = z["kind"]
        s = z["score"]
        p = z["plan"]
    js = np.flatnonzero((kind >= 6) | (rows % 400 == 0))
    scores = []
    for i in np.unique(rows[js]):
        use = js[rows[js] == i]
        y, z = local_score.drive(i, p[use])
        scores.append(y)
    a = np.concatenate(scores) if scores else np.empty((0, 7))
    packed(W / "checked" / read.name, index=js, score=a, delta=np.abs(a - s[js]), kind=kind[js])
    return len(js)


if __name__ == "__main__":
    local_score.setup()
    out = W / "checked"
    out.mkdir(exist_ok=True)
    todo = set(range(0, len(np.load(W / "gaps.npy")), 32)) - set(int(p.stem) for p in out.glob("*.npz"))
    with get_context("fork").Pool(3) as pool:
        while todo:
            ready = sorted(todo & set(int(p.stem) for p in (W / "selected").glob("*.npz")))
            if not ready:
                time.sleep(3)
                continue
            for _ in pool.imap_unordered(audit, ready):
                pass
            todo.difference_update(ready)
            print("pending", len(todo), time.ctime())
