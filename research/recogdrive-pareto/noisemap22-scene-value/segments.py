"""Row-aligned summaries of frozen prompt states, shared by fitting and live selection.

The upstream cache stores no image mask. These are consecutive sequence segments
and may contain left padding, image content, or prompt text.
"""
import hashlib
from pathlib import Path

import numpy as np


COUNT, WIDTH, DIM = 28, 100, 1536
N_TOKENS = COUNT * WIDTH


def _check(ok, why):
    if not ok:
        raise ValueError(why)


def blocks(tokens):
    """Pool a single float32 last_hidden_state, preserving the original sequence order."""
    h = np.asarray(tokens)
    _check(h.shape == (N_TOKENS, DIM) and h.dtype == np.float32, "expected float32 [2800,1536]")
    result = h.reshape(COUNT, WIDTH, DIM).mean(axis=1, dtype=np.float32)
    _check(np.isfinite(result).all(), "nonfinite state")
    return result


def _rows(ids):
    ids = np.asarray(ids)
    _check(ids.ndim == 1 and ids.dtype.kind in "iu" and ids.size > 0 and
           ids.min() >= 0 and ids.max() <= np.iinfo(np.int64).max and
           np.unique(ids).size == ids.size, "invalid or repeated row")
    return ids.astype(np.int64, copy=False)


def _observations(ids, x):
    x = np.asarray(x)
    _check(x.ndim == 2 and x.shape[0] == len(ids) and x.shape[1] >= DIM and
           x.dtype.kind == "f", "expected raw route observations aligned with rows")
    return x[:, :DIM]


def _validate(b, x):
    # The reference reduces the original tokens in float32 on the GPU. Allow
    # reduction-order roundoff, but reject row permutations and normalized x.
    for start in range(0, len(x), 128):
        part = b[start:start+128]
        _check(np.isfinite(part).all(), "nonfinite segments")
        np.testing.assert_allclose(part.mean(axis=1, dtype=np.float64), x[start:start+128],
                                   rtol=5e-5, atol=1e-4, equal_nan=False,
                                   err_msg="segment mean vs raw route input")


def build(feature_local, nav8, ids, x, out):
    """Stream only requested bfloat16 rows. Never overwrite an existing archive."""
    feature_local, out = Path(feature_local), Path(out)
    if out.exists():
        raise FileExistsError(out)
    ids = _rows(ids)
    x = _observations(ids, x)
    tokens = np.load(Path(nav8) / "tokens.npy", allow_pickle=False)
    _check(tokens.ndim == 1 and ids.max() < len(tokens), "row outside token index")
    _check((feature_local / "complete").read_text().strip() ==
           hashlib.sha256(tokens.tobytes()).hexdigest(), "VLM index checksum")
    source = feature_local / "vision.dat"
    size = N_TOKENS * DIM
    stride = size * np.dtype(np.uint16).itemsize
    _check(source.stat().st_size == len(tokens) * stride, "VLM cache size")
    result = np.empty((len(ids), COUNT, DIM), np.float32)
    with source.open("rb") as src:
        for i in ids.argsort():
            src.seek(int(ids[i]) * stride)
            bits = np.fromfile(src, dtype=np.uint16, count=size)
            _check(bits.size == size, "incomplete VLM row")
            # bfloat16 occupies the upper half of IEEE float32 (not IEEE float16).
            value = bits.astype(np.uint32)
            value <<= 16
            result[i] = blocks(value.view(np.float32).reshape(N_TOKENS, DIM))
    _validate(result, x)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as stream:
        np.savez(stream, row=ids, blocks=result)


def read(path, ids, x):
    """Load an ordered subset of a private segment archive and check against raw x."""
    ids = _rows(ids)
    x = _observations(ids, x)
    with np.load(path, allow_pickle=False) as a:
        rows = _rows(a["row"])
        order = rows.argsort()
        pos = np.searchsorted(rows[order], ids)
        _check((pos < len(rows)).all() and np.array_equal(rows[order[pos]], ids),
               "missing segment rows")
        b = a["blocks"]
    _check(b.shape == (len(rows), COUNT, DIM) and b.dtype == np.float32, "segment layout")
    if not np.array_equal(rows, ids):
        b = b[order[pos]]
    _validate(b, x)
    return b
