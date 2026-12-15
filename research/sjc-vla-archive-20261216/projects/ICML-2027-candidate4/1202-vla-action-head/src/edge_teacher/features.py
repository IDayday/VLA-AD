"""Compact frozen VLM spatial tokens and causal motion state for a continuous action readout."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from roster import TASK

RAW = TASK / "runtime/corpus-raw"


def decode(array):
    if array.dtype == np.uint16:
        return (array.astype(np.uint32) << 16).view(np.float32)
    return np.asarray(array, dtype=np.float32)


@lru_cache(maxsize=8)
def channel_hash(width, bins):
    if width % bins:
        raise ValueError("Embedding width must be divisible by the signed projection dimension")
    rng = np.random.default_rng(270994 + width + bins)
    return rng.permutation(width), rng.choice(np.array([-1, 1], np.float32), width)


def compress(values, bins):
    order, signs = channel_hash(values.shape[-1], bins)
    shuffled = values[..., order] * signs
    return shuffled.reshape(*values.shape[:-1], bins, -1).sum(-1) / np.sqrt(np.float32(values.shape[-1] // bins))


def edge_parts(z, query, camera, times):
    positions = np.arange(len(z))
    roi = decode(z).reshape(len(z), 22, 6, 2048)
    current, changes = [], []
    for cid in (0, 1, 2, 3, 5, 6):
        select = camera == cid
        if not select.any(-1).all():
            raise ValueError(f"Missing Edge camera {cid}")
        newest = 21 - np.where(select, times, -2**31)[:, ::-1].argmax(-1)
        oldest = np.where(select, times, 2**31 - 1).argmin(-1)
        target = roi[positions, newest]
        current.append(compress(target, 16))
        changes.append(compress(target.mean(1) - roi[positions, oldest].mean(1), 16))
    return np.column_stack([np.stack(current, 1).reshape(len(z), -1), np.stack(changes, 1).reshape(len(z), -1),
                            compress(decode(query), 256)]).astype(np.float32)


def recog_parts(z, mask):
    visual = decode(z)
    groups = visual.reshape(len(z), 16, 4, 1536)
    weights = mask.reshape(len(z), 16, 4, 1)
    means = (groups * weights).sum(2) / np.maximum(weights.sum(2), 1)
    global_mean = (visual * mask[..., None]).sum(1) / np.maximum(mask.sum(1, keepdims=True), 1)
    return np.column_stack([compress(means.astype(np.float32), 32).reshape(len(z), -1),
                            compress(global_mean.astype(np.float32), 256)]).astype(np.float32)


def read_metadata(split, tokens, keys):
    root = RAW / split
    identities = np.load(root / "token.npy", mmap_mode="r")
    lookup = {str(t): i for i, t in enumerate(identities)}
    offsets = np.array([lookup[t] for t in tokens])
    if not np.array_equal(identities[offsets], tokens):
        raise ValueError("Causal metadata token mismatch")
    return {key: np.asarray(np.load(root / f"{key}.npy", mmap_mode="r")[offsets]) for key in keys}


def visual_features(branch, root, split, tokens):
    wanted = {str(t): i for i, t in enumerate(tokens)}
    if len(wanted) != len(tokens):
        raise ValueError("Duplicate inference keys")
    if branch == "recog":
        base = RAW / split
        identity, z, mask = (np.load(base / f"{k}.npy", mmap_mode="r") for k in ("token", "z", "mask"))
        offsets = np.flatnonzero(np.isin(identity, tokens))
        if len(offsets) != len(tokens):
            raise ValueError("ReCog source does not cover the cohort")
        result = np.empty((len(tokens), 768), np.float32)
        for ix in range(0, len(offsets), 24):
            rows = offsets[ix:ix + 24]
            where = [wanted[str(x)] for x in identity[rows]]
            result[where] = recog_parts(z[rows], mask[rows])
        return result

    result = np.empty((len(tokens), 928), np.float32)
    seen = np.zeros(len(tokens), bool)
    for receipt in sorted((Path(root) / split).glob("chunk*/complete.json")):
        folder = receipt.parent
        info = json.loads(receipt.read_bytes())
        identity = np.load(folder / "token.npy", allow_pickle=False).astype(str)
        if len(identity) != info["count"]:
            raise ValueError(f"Invalid Edge feature chunk {folder}")
        pairs = [(n, wanted[t]) for n, t in enumerate(identity) if t in wanted]
        if not pairs:
            continue
        rows, dest = np.asarray(pairs).T
        if seen[dest].any() or len(np.unique(dest)) != len(dest):
            raise ValueError(f"Duplicate Edge feature token in {folder}")
        arrays = [np.load(folder / f"{k}.npy", mmap_mode="r") for k in ("z", "query", "camera", "capture_offset_us")]
        for start in range(0, len(rows), 12):
            use = slice(start, start + 12)
            result[dest[use]] = edge_parts(*(a[rows[use]] for a in arrays))
        seen[dest] = True
        if seen.all():
            break
    if not seen.all():
        raise FileNotFoundError(f"{root}/{split} has {seen.sum()}/{len(seen)} selected Edge observations")
    return result


def fit_basis(visual, aux):
    rng = np.random.default_rng(270995)
    return {
        "visual_mean": visual.mean(0, dtype=np.float64), "visual_scale": np.maximum(visual.std(0, dtype=np.float64), .05),
        "aux_mean": aux.mean(0, dtype=np.float64), "aux_scale": np.maximum(aux.std(0, dtype=np.float64), .08),
        "vision_weights": rng.normal(size=(visual.shape[1], 384)) / np.sqrt(visual.shape[1]),
        "motion_weights": rng.normal(size=(aux.shape[1], 384)) / np.sqrt(aux.shape[1]),
        "motion_only_weights": rng.normal(size=(aux.shape[1], 160)) / np.sqrt(aux.shape[1]),
        "bias": rng.uniform(-1, 1, size=384), "motion_bias": rng.uniform(-1, 1, size=160),
    }


def design(visual, aux, basis):
    v = np.clip((visual - basis["visual_mean"]) / basis["visual_scale"], -8, 8)
    a = np.clip((aux - basis["aux_mean"]) / basis["aux_scale"], -8, 8)
    cross = np.tanh(v @ basis["vision_weights"] + a @ basis["motion_weights"] + basis["bias"])
    state = np.tanh(a @ basis["motion_only_weights"] + basis["motion_bias"])
    return np.column_stack([np.ones(len(v)), v, 2 * a, 2 * cross, 2 * state])


def encode_action(poses, aux):
    t = np.arange(1, 9, dtype=np.float64) / 2
    p = np.asarray(poses, np.float64)
    return np.stack([p[..., 0] - aux[:, 16, None] * t, p[..., 1] - aux[:, 17, None] * t,
                     np.sin(p[..., 2]), np.cos(p[..., 2]) - 1], axis=-1).reshape(len(p), 32)


def decode_action(value, aux):
    t = np.arange(1, 9, dtype=np.float64) / 2
    p = np.asarray(value, np.float64).reshape(len(aux), 8, 4)
    return np.stack([p[..., 0] + aux[:, 16, None] * t, p[..., 1] + aux[:, 17, None] * t,
                     np.arctan2(p[..., 2], 1 + p[..., 3])], axis=-1)
