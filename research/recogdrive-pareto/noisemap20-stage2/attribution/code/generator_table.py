"""Pair the exact epoch 51 to 60 supervision rows with a common per-slot replacement mask."""

from pathlib import Path
import argparse
import hashlib
import json
import os
import numpy as np
from audit import summary

P1 = Path(os.environ["P1"])
NAV = Path(os.environ["NAV8"])
HIGH = Path(os.environ["HIGH"])
DES = P1 / "design"
N = 103288
K = 8


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def sha(path):
    with open(path, "rb") as f:
        h = hashlib.sha256()
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
        return h.hexdigest()


def load(k, root=DES):
    return np.load(root / (k + ".npy"), mmap_mode="r", allow_pickle=False)


def sources():
    split = load("split")
    g = load("group")
    label = load("label")
    offsets = load("offset", NAV).astype(np.int64)
    assert (
        offsets.shape == (N + 1,) and offsets[0] == 0 and np.all(np.diff(offsets) > 0)
    )
    owner = np.repeat(np.arange(N, dtype=np.int32), np.diff(offsets))
    score = load("v1", HIGH.parent)
    meta = json.loads((HIGH.parent / "merged.json").read_bytes())
    assert meta["test_overlap"] == 0 and score.shape == (meta["n_candidate"], 7) == (
        len(label),
        7,
    )
    assert (
        offsets[-1] == len(label) == len(owner) == 6361295
        and np.isin(label, np.arange(8)).all()
    )
    np.testing.assert_array_equal(load("tokens", NAV), load("tokens", HIGH))
    with np.load(P1 / "tracked.npz") as f:
        np.testing.assert_array_equal(f["execution"], label)
    idx = np.flatnonzero(load("keep_full", HIGH))
    np.testing.assert_array_equal(idx, load("source_id", HIGH))
    np.testing.assert_array_equal(label[idx], load("execution", HIGH))
    for i in range(0, len(idx), 65536):
        np.testing.assert_allclose(
            score[idx[i : i + 65536]],
            load("score", HIGH)[i : i + 65536],
            atol=1e-6,
            rtol=0,
        )
    assert np.isfinite(score).all()
    np.testing.assert_allclose(
        score[:, 0],
        score[:, 1]
        * score[:, 2]
        * (5 * score[:, 3] + 5 * score[:, 4] + 2 * score[:, 5])
        / 12,
        atol=2e-6,
    )
    f = (score[:, [1, 2, 4, 5, 6]] >= 0.999999).all(1)
    assert f[idx].all()
    key = K * owner + label
    count = np.bincount(key, minlength=N * K)
    np.testing.assert_array_equal(count.reshape(N, K) > 0, load("support"))
    gtrain = g[split == 0]
    assert len(gtrain) == 85109 and not set(gtrain) & set(g[split == 1])
    return split, g, label, score, f, key, count


def lookup(pool, key):
    n = np.bincount(key[pool], minlength=N * K)
    start = np.cumsum(n) - n
    return n, start


def frame_summary(cols, classes, codes, logs):
    result = {}
    for j in range(-1, 8):
        i = np.ones(len(classes), dtype=bool) if j < 0 else classes == j
        if not i.any():
            continue
        by = {k: v[i] for k, v in cols.items()}
        key = codes[i]
        # Every slot retains its original weight within its log.
        result["overall" if j < 0 else str(j)] = dict(
            slots=int(i.sum()),
            groups=len(set(key)),
            logs=len(set(logs[i])),
            counts={k: int(v.sum()) for k, v in by.items() if v.dtype == bool},
            log_equal=summary(by, logs[i]),
            raw_means={k: float(v.mean() * 100) for k, v in by.items()},
            quantiles={
                k: np.quantile(by[k], [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).tolist()
                for k in ("origin_P", "within_pass_span", "within_pass_iqr")
            },
        )
    return result


def generate(out, seed):
    out.mkdir(exist_ok=True, parents=True)
    assert not (out / "table.json").exists()
    split, g, label, s, f, key, count = sources()
    rows = np.flatnonzero(split == 0)
    designs = load(f"select{seed}")
    exposure = json.loads((DES / "exposure.json").read_bytes())
    assert exposure["seeds"][str(seed)]["indices"] == digest(designs)
    p = s[:, 3]
    shape = (10, len(rows))
    orig = designs[50:60].copy()
    assert orig.shape == shape
    z = label[orig]
    q = rows[None, :] * K + z
    np.testing.assert_array_equal(key[orig], q)
    witnesses = f & (split[key // K] == 0)
    pool = np.flatnonzero(witnesses)
    pool = pool[np.lexsort((-p[pool], key[pool]))]
    n, begin = lookup(pool, key)
    maxpass = np.zeros_like(n, dtype=float)
    minpass = np.zeros_like(maxpass)
    q25 = np.zeros_like(maxpass)
    q75 = np.zeros_like(maxpass)
    threshold = np.full_like(maxpass, np.inf)
    ok = n > 0
    b = begin[ok]
    size = n[ok]
    maxpass[ok] = p[pool[b]]
    minpass[ok] = p[pool[b + size - 1]]

    def quantile(v):
        d = (size - 1) * (1 - v)
        lo = np.floor(d).astype(int)
        hi = np.ceil(d).astype(int)
        return p[pool[b + lo]] * (1 - (d - lo)) + p[pool[b + hi]] * (d - lo)

    q25[ok] = quantile(0.25)
    q75[ok] = quantile(0.75)
    threshold[ok] = p[pool[b + (size - 1) // 4]]
    top = pool[p[pool] >= threshold[key[pool]]]
    high, first = lookup(top, key)
    assert np.all(high <= n) and np.all(high >= (n + 3) // 4)
    # The candidate order is descending progress with original row as tie breaker.
    # The top set is a prefix. The two draws use the same within-set uniform quantile.
    lower = np.full(N * K, np.inf)
    upper = np.full(N * K, -np.inf)
    tr = np.flatnonzero(split[key // K] == 0)
    np.minimum.at(lower, key[tr], p[tr])
    np.maximum.at(upper, key[tr], p[tr])
    eligible = (z != 0) & (count[q] > 1) & (n[q] > 0) & ((upper[q] - lower[q]) > 1e-6)
    if seed == 19:
        s1, s2 = 205119, 205120
    else:
        s1, s2 = 205100 + seed, 205101 + seed
    mask = (np.random.default_rng(s1).random(shape) < 0.25) & eligible
    uniform = np.random.default_rng(s2).random(shape)
    arrays = dict(
        rows=rows.astype(np.int32), z=z, mask=mask, eligible=eligible, G0=orig
    )
    for name, idx, offset, num in [("G1", pool, begin, n), ("G2", top, first, high)]:
        outids = orig.copy()
        codes = q[mask]
        choose = offset[codes] + (uniform[mask] * num[codes]).astype(int)
        outids[mask] = idx[choose]
        assert f[outids[mask]].all()
        np.testing.assert_array_equal(key[outids], q)
        np.testing.assert_array_equal(outids[~mask], orig[~mask])
        arrays[name] = outids
    a, b = arrays["G1"], arrays["G2"]
    np.testing.assert_array_equal(a[n[q] <= 1], b[n[q] <= 1])
    assert np.all(p[b[mask]] >= threshold[q[mask]]) and np.all(p[b] >= p[a])
    np.testing.assert_array_equal(f[a], f[b])
    assert np.all(a[z == 0] == orig[z == 0]) and np.all(b[z == 0] == orig[z == 0])
    stats = dict(
        origin_F=f[orig],
        origin_P=p[orig],
        multiple=count[q] > 1,
        has_pass=n[q] > 0,
        has_two_pass=n[q] > 1,
        eligible=eligible,
        replaced=mask,
        changed_G1=a != orig,
        changed_G2=b != orig,
        contrast=b != a,
        within_pass_span=maxpass[q] - minpass[q],
        within_pass_iqr=q75[q] - q25[q],
        gain_F=f[a].astype(float) - f[orig],
        G1_F=f[a],
        G1_P=p[a],
        G2_P=p[b],
        gain_G2_G1=p[b] - p[a],
        high90=f[b] & (s[b, 0] >= 0.9),
    )
    detail = frame_summary(
        {k: v.ravel() for k, v in stats.items()},
        z.ravel(),
        q.ravel(),
        np.broadcast_to(g[rows], shape).ravel(),
    )
    dst = out / "targets.npz"
    with dst.with_suffix(".tmp").open("wb") as handle:
        np.savez(handle, **arrays)
    dst.with_suffix(".tmp").replace(dst)
    record = dict(
        seed=seed,
        start=51,
        end=60,
        shape=shape,
        rows=len(rows),
        mask_seed=s1,
        within_seed=s2,
        table=sha(dst),
        input_schedule=digest(designs),
        code=sha(__file__),
        protocol=sha(Path(__file__).with_name("design.md")),
        fingerprints={k: digest(v) for k, v in arrays.items()},
        sources=dict(
            tracked=digest(label),
            score=sha(HIGH.parent / "v1.npy"),
            offset=sha(NAV / "offset.npy"),
            split=digest(split),
            log_groups=digest(g),
            tokens=digest(load("tokens", NAV)),
            plans=sha(NAV / "plan.npy"),
        ),
        classes=detail,
    )
    (out / "table.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )
    print(
        "eligible,drawn,contrast",
        int(eligible.sum()),
        int(mask.sum()),
        int((b != a).sum()),
        flush=True,
    )
    for k in ("origin_F", "origin_P", "gain_F", "gain_G2_G1", "within_pass_span"):
        print(k, detail["overall"]["log_equal"][k])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("--seed", type=int, default=19, choices=[19, 37, 71])
    args = a.parse_args()
    generate(args.out, args.seed)
