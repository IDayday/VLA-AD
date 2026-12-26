from pathlib import Path
import numpy as np
import json, time

H = Path(__file__).resolve().parent
R = H.parent
W = H / "private"
N = 103288
SNAP = R / "gridstart18/snapshot"


def raw(path):
    for k in range(5):
        try:
            return path.read_bytes()
        except OSError:
            if k == 4:
                raise
            time.sleep(0.4 * (k + 1))


def load(path):
    return json.loads(raw(path))


def save(path, **k):
    temp = path.with_suffix(".part")
    with temp.open("wb") as f:
        np.savez_compressed(f, **k)
    temp.replace(path)


def read(s, d="intentcomplete19/private/navtrain8_v1"):
    return np.load(R / d / (s + ".npy"), mmap_mode="r", allow_pickle=False)


def common():
    W.mkdir(exist_ok=True, mode=0o700)
    global off, plan, tokens, high, split, gt, segments, rows, grid_only
    off, plan, tokens, kind, parent = map(read, ["offset", "plan", "tokens", "kind", "parent"])
    high = read("keep_full", "pdmscut20/private/navtrain8_pdms_v1")
    split = read("split", "pdmscut20/private/navtrain8_pdms_v1")
    assert np.array_equal(tokens, read("tokens", "pdmscut20/private/navtrain8_pdms_v1"))
    segments = load(R / "gridstart18/manifest.json")["segments"]
    rows = load(SNAP / "meta/train103.json")
    assert [r["token"] for r in rows] == tokens.tolist() and len(rows) == N
    map_source = read("sources", "labels8_19/private")
    grid_only = (kind <= 2) & (parent >= 0) & ((map_source[parent] & 1) > 0)
    gt = np.load(R / "pdmscut20/private/gt.npz")["gt"]


def v1():
    scores = np.load(R / "pdmscut20/private/v1.npy", mmap_mode="r")[:, 0].astype("f8") * 100
    assert np.array_equal(
        scores[high], read("score", "pdmscut20/private/navtrain8_pdms_v1")[:, 0].astype("f8") * 100
    )
    q = np.maximum.reduceat(scores, off[:-1])
    h = np.maximum.reduceat(np.where(high, scores, -1.0), off[:-1])
    res = {}
    for name, keep in [("navtrain", np.ones(N, bool)), ("train", split == 0), ("val", split == 1)]:
        hit = keep & (h >= 0)
        res[name] = dict(
            n=int(keep.sum()),
            gt=float(gt[keep, 0].mean() * 100),
            full=float(q[keep].mean()),
            full_perfect=int((q[keep] >= 99.99999).sum()),
            high_n=int(hit.sum()),
            high_best=float(h[hit].mean()),
            full_matched=float(q[hit].mean()),
            expert_matched=float(gt[hit, 0].mean() * 100),
        )
    return res


if __name__ == "__main__":
    common()
    print(
        "grid",
        grid_only.sum(),
        (~grid_only).sum(),
        (np.add.reduceat((~grid_only).astype("i4"), off[:-1]) > 0).sum(),
    )
    print(v1())
    (W / "v1.json").write_text(json.dumps(v1(), indent=2))
