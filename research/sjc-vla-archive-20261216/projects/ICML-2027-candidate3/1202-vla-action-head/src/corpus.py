"""Join sensor-only VLM features to separate NAVTRAIN labels by scene token."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from pack_labels import atomic_json


def build(features, labels, out, allow_partial=False):
    index = json.loads((features / "INDEX.json").read_text())
    identity = index["identity"]
    if index["status"] != "PASS" or (identity["limit"] is not None and not allow_partial):
        raise ValueError("Expected a verified feature population")
    split = identity["split"]
    scored = split in ("TRAIN", "TUNE")
    if scored != (labels is not None):
        raise ValueError("Only development populations may carry labels")
    ordered = sorted(index["rows"], key=lambda r: r["token"])
    tokens = np.array([r["token"] for r in ordered])
    if len(np.unique(tokens)) != len(tokens) or any(r["split"] != split for r in ordered):
        raise ValueError("Feature identity conflict")
    out.mkdir(parents=True, exist_ok=True)
    done = out / "complete.json"
    identity_hash = hashlib.sha256((features/"INDEX.json").read_bytes()).hexdigest()
    if done.is_file():
        if json.loads(done.read_text())["source_index_sha256"] != identity_hash:
            raise ValueError("Output has already been used for another population")
        return
    start = time.monotonic()
    by_chunk = {}
    for i, row in enumerate(ordered):
        by_chunk.setdefault(row["shard"], []).append((row["offset"], i))
    shapes = {"prefix":((67,1536), np.float16), "aux":((24,),np.float32)}
    if scored:
        shapes["labels"] = ((8,3), np.float32)
    for field, (shape, dtype) in shapes.items():
        dest = np.lib.format.open_memmap(out / f"{field}.tmp.npy", mode="w+", dtype=dtype,
                                         shape=(len(tokens), *shape))
        for shard, pairs in by_chunk.items():
            source = np.load(features / shard / f"{field}.npy")
            if source.shape[1:] != shape or not np.isfinite(source).all():
                raise ValueError(f"Invalid {field} in {shard}")
            offsets, rows = np.array(pairs).T
            dest[rows] = source[offsets]
        del dest
        (out/f"{field}.tmp.npy").replace(out/f"{field}.npy")
    if scored:
        d = json.loads((labels/"index.json").read_text())
        if d["split"] != split:
            raise ValueError("Label split mismatch")
        target_rows = {k:i for i,k in enumerate(tokens)}
        count = np.zeros(len(tokens), dtype=np.uint8)
        dest = np.lib.format.open_memmap(out/"metrics.tmp.npy", mode="w+", dtype=np.uint8,
                                         shape=(len(tokens),8,8192))
        exact = np.lib.format.open_memmap(out/"progress.tmp.npy", mode="w+", dtype=np.float16,
                                          shape=(len(tokens),8192))
        for chunk in sorted(labels.glob("chunk-*")):
            src_tokens = np.load(chunk/"token.npy")
            ix = [(j,target_rows[t]) for j,t in enumerate(src_tokens) if t in target_rows]
            if not ix:
                continue
            j,k = np.array(ix).T
            dest[k] = np.load(chunk/"metrics.npy",mmap_mode="r")[j]
            exact[k] = np.load(chunk/"progress.npy",mmap_mode="r")[j]
            count[k] += 1
        if not np.all(count==1):
            raise ValueError("Labels missing or duplicated")
        del dest, exact
        for field in ["metrics","progress"]:
            (out/f"{field}.tmp.npy").replace(out/f"{field}.npy")
    np.save(out/"tokens.npy", tokens)
    np.save(out/"logs.npy", np.array([r["log_id"] for r in ordered]))
    atomic_json(done, {"status":"PASS","count":len(tokens),"split":split,"labels":scored,
                       "features":str(features.resolve()),"dense_source":str(labels.resolve()) if labels else None,
                       "source_index_sha256":identity_hash,"seconds":time.monotonic()-start})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-partial",action="store_true")
    a=parser.parse_args()
    build(a.features,a.labels,a.out,a.allow_partial)
