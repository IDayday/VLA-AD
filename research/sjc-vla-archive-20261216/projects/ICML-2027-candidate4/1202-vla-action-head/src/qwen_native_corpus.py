"""Merge verified native features with the registered static experiment's ordering."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import uuid

import numpy as np

from qwen_native import SPLITS, TASK, native_path
from qwen_native_features import LAYOUT, MASK, SLOTS, WIDTH
from qwen_native_pack import accepted, input_rows, jobs, load, read_json, sha, write_json


def merge(plan_root, exports, corpus, reference, split):
    work = jobs(plan_root, [split])
    plan, plan_sha = work[0][2:]
    profile = plan["profile"]
    if profile == "bench":
        raise ValueError("Throughput cohorts cannot become a research corpus")
    engineering = profile == "dsw"
    by_id = {}
    blocks = []
    for folder, item, plan, digest in work:
        proof = accepted(exports, item, plan, digest, hashes=True)
        if proof is None:
            raise FileNotFoundError(f"Native feature block incomplete: {split}/{item['name']}")
        rows = input_rows(folder, item)
        path = exports / split / item["name"]
        ids, tokens = load(path / "index.npy"), load(path / "token.npy")
        row_ids, row_tokens = [r["index"] for r in rows], [r["token"] for r in rows]
        if ids.dtype != np.int64 or ids.tolist() != row_ids or tokens.tolist() != row_tokens:
            raise ValueError(f"Native identities changed at {path}")
        if any(k in by_id for k in row_ids) or len(set(row_ids)) != len(row_ids):
            raise ValueError("Repeated original scene ID")
        by_id.update(zip(row_ids, row_tokens, strict=True))
        blocks.append((path, ids, tokens))
    if (len(by_id) != plan["count"] or len(set(by_id.values())) != len(by_id)
            or not engineering and len(by_id) != plan["source_identity"][split]["rows"]):
        raise ValueError("Unexpected native corpus coverage")
    parent = None
    if split in ("TRAIN", "TUNE"):
        ref = reference / split
        parent = read_json(ref / "complete.json")
        all_ids, all_tokens = load(ref / "index.npy"), load(ref / "token.npy")
        picked = np.flatnonzero(np.isin(all_ids, list(by_id)))
        indices, tokens = all_ids[picked], all_tokens[picked]
        if (len(picked) != len(by_id) or tokens.tolist() != [by_id[int(i)] for i in indices]
                or not engineering and (len(picked) != parent["rows"] or not parent["is_full"])):
            raise ValueError("Static sampling reference does not bind the native source identities")
    else:
        indices = np.array(list(by_id), dtype=np.int64)
        tokens = np.asarray(list(by_id.values()), dtype=str)
    mapping = {int(k): pos for pos, k in enumerate(indices)}
    count = len(indices)
    dest = corpus / split
    temp = dest.with_name(f".{split}-{uuid.uuid4().hex}")
    if dest.exists():
        raise FileExistsError(dest)
    temp.mkdir()
    try:
        targets = {
            name: np.lib.format.open_memmap(temp / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)
            for name, dtype, shape in (("z", np.uint16, (count, SLOTS, WIDTH)), ("mask", np.bool_, (count, SLOTS)),
                                       ("aux", np.float32, (count, 24)))
        }
        found = np.zeros(count, dtype=bool)
        for path, ids, incoming_tokens in blocks:
            positions = np.asarray([mapping[int(i)] for i in ids], dtype=np.int64)
            if found[positions].any() or not np.array_equal(tokens[positions], incoming_tokens):
                raise ValueError("Unexpected duplicate or mismatched native corpus merge")
            for name, target in targets.items():
                incoming = load(path / f"{name}.npy")
                if incoming.shape != (len(ids), *target.shape[1:]) or incoming.dtype != target.dtype:
                    raise ValueError(f"Native feature array shape/dtype changed: {path}/{name}")
                target[positions] = incoming
            if not np.all(targets["mask"][positions] == MASK) or np.any(targets["z"][positions, 48:52]):
                raise ValueError("Native visual gap must be zero and masked")
            found[positions] = True
        if not found.all():
            raise ValueError("A native scene was never merged")
        if parent is not None and not np.array_equal(targets["aux"], load(ref / "aux.npy")[picked]):
            raise ValueError("Native 24-D aux differs from the common corpus")
        for arr in targets.values():
            arr.flush()
        np.save(temp / "index.npy", indices, allow_pickle=False)
        np.save(temp / "token.npy", tokens, allow_pickle=False)
        if split == "TRAIN":
            fields = ("gt", "label_row", "partners")
            if engineering:
                for name in fields[:2]:
                    np.save(temp / f"{name}.npy", load(ref / f"{name}.npy")[picked], allow_pickle=False)
                original = load(ref / "partners.npy")[picked]
                partners = np.full_like(original, -1)
                compact = {old: new for new, old in enumerate(picked.tolist())}
                for at, values in enumerate(original):
                    retained = [compact[int(i)] for i in values if int(i) in compact]
                    partners[at, :len(retained)] = retained
                if not np.any(partners[:, 0] >= 0):
                    raise ValueError("No paired source scene in the engineering corpus")
                np.save(temp / "partners.npy", partners, allow_pickle=False)
            else:
                for name in fields:
                    os.link(ref / f"{name}.npy", temp / f"{name}.npy")
        metadata = dict(split=split, rows=count, width=WIDTH, engineering=engineering, is_full=not engineering,
                        format=LAYOUT, shape=[SLOTS, WIDTH], representation_sha256=plan_sha,
                        token_sha256=hashlib.sha256(tokens.tobytes()).hexdigest(),
                        key_lengths=plan["source_identity"][split]["key_lengths"],
                        parent_sampling_receipt=sha(ref / "complete.json") if parent is not None else None,
                        files={p.name: sha(p) for p in temp.iterdir()},
                        labels_connected_only_for_train=split == "TRAIN")
        write_json(temp / "complete.json", metadata)
        temp.rename(dest)
        print(split, count, metadata["representation_sha256"], flush=True)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=TASK / "runtime/corpus-raw")
    parser.add_argument("--split", choices=SPLITS, nargs="+", required=True)
    args = parser.parse_args()
    plan, features, output = map(native_path, (args.plan, args.features, args.out))
    output.mkdir(exist_ok=True, parents=True)
    for split in args.split:
        merge(plan, features, output, args.reference.resolve(), split)


if __name__ == "__main__":
    main()
