"""Join untruncated Qwen observations to the current experiment's same static TRAIN sampling axes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid

import numpy as np

from features_data import TASK, read_json
from features_pack import sha
from qwen_backbone import SLOTS, runtime_path
from qwen_backbone_pack import COUNTS, FORMAT, accept, input_rows, load, write_json


def identities(source, plan):
    by_id, by_token, work = {}, set(), []
    profile_sha = sha(source / "plan.json")
    for item in plan["chunks"]:
        if accept(source, item, plan, profile_sha, checksums=True) is None:
            raise FileNotFoundError(f"Missing observation block {item['name']}")
        rows = input_rows(source, item)
        path = source / item["name"]
        ids, tokens = load(path / "index.npy"), load(path / "token.npy")
        if ids.tolist() != [row["index"] for row in rows] or tokens.tolist() != [row["token"] for row in rows]:
            raise ValueError("Qwen chunk altered or truncated an original scene key")
        work.append((path, ids, tokens))
        for index, token in zip(ids.tolist(), tokens.tolist(), strict=True):
            if index in by_id or token in by_token:
                raise ValueError("Duplicate complete source key")
            by_id[index] = token
            by_token.add(token)
    if len(by_id) != plan["count"] or not plan["engineering"] and len(by_id) != COUNTS[plan["split"]]:
        raise ValueError("Incorrect frozen representation population")
    return by_id, work, profile_sha


def emit(root, output, split, reference):
    source, dest = root / split, output / split
    plan = read_json(source / "plan.json")
    if plan["format"] != FORMAT or plan["split"] != split or dest.exists():
        raise ValueError("Expected a fresh ordered corpus from the frozen Qwen observations")
    by_id, blocks, plan_hash = identities(source, plan)
    if split in ("TRAIN", "TUNE"):
        ref = reference / split
        prior = read_json(ref / "complete.json")
        original_indices, original_tokens = load(ref / "index.npy"), load(ref / "token.npy")
        picked = np.flatnonzero(np.isin(original_indices, list(by_id)))
        indices, tokens = original_indices[picked], original_tokens[picked]
        if (len(picked) != len(by_id) or not np.array_equal(tokens, [by_id[int(i)] for i in indices])
                or not plan["engineering"] and (len(picked) != prior["rows"] or not prior["is_full"])):
            raise ValueError("Current experimental metadata does not match all Qwen input identities")
    else:
        indices = np.array(list(by_id), dtype=np.int64)
        tokens = np.asarray(list(by_id.values()), dtype=str)
        ref, prior, picked = None, None, None
    n = len(indices)
    lookup = {int(index): pos for pos, index in enumerate(indices)}
    temp = dest.with_name(f".{split}-{uuid.uuid4().hex}")
    temp.mkdir()
    found = np.zeros(n, dtype=bool)
    try:
        target = {
            name: np.lib.format.open_memmap(temp / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)
            for name, dtype, shape in (("z", np.uint16, (n, SLOTS, plan["width"])),
                                       ("mask", np.bool_, (n, SLOTS)), ("aux", np.float32, (n, 24)))
        }
        for path, ids, raw_tokens in blocks:
            offsets = np.array([lookup[int(index)] for index in ids])
            if found[offsets].any() or not np.array_equal(tokens[offsets], raw_tokens):
                raise ValueError("Corpus merge has duplicate or changed keys")
            for name, arr in target.items():
                incoming = load(path / f"{name}.npy")
                if incoming.shape != (len(offsets), *arr.shape[1:]) or incoming.dtype != arr.dtype:
                    raise ValueError(f"Malformed committed Qwen feature data {path}/{name}")
                arr[offsets] = incoming
            found[offsets] = True
        if not found.all() or not target["mask"][:, :52].all():
            raise ValueError("Missing image slots or scene rows")
        if ref is not None and not np.array_equal(target["aux"], load(ref / "aux.npy")[picked]):
            raise ValueError("24-D current ego state differs from the first backbone")
        for arr in target.values():
            arr.flush()
        np.save(temp / "index.npy", indices, allow_pickle=False)
        np.save(temp / "token.npy", np.asarray(tokens, dtype=str), allow_pickle=False)
        if split == "TRAIN":
            want = ("gt", "partners", "label_row")
            if not plan["engineering"]:
                for name in want:
                    os.link(ref / f"{name}.npy", temp / f"{name}.npy")
            else:
                for name in ("gt", "label_row"):
                    np.save(temp / f"{name}.npy", load(ref / f"{name}.npy")[picked], allow_pickle=False)
                former = load(ref / "partners.npy")[picked]
                rewritten = np.full(former.shape, -1, dtype=former.dtype)
                lookup_small = {int(old): new for new, old in enumerate(picked)}
                for i, row in enumerate(former):
                    hits = [lookup_small[int(partner)] for partner in row if int(partner) in lookup_small]
                    rewritten[i, :len(hits)] = hits
                if not (rewritten[:, 0] >= 0).any():
                    raise ValueError("Engineering TRAIN case subset did not keep a true pair")
                np.save(temp / "partners.npy", rewritten, allow_pickle=False)
        metadata = {"split": split, "rows": n, "width": plan["width"], "engineering": plan["engineering"],
                    "is_full": not plan["engineering"], "key_lengths": dict(plan["source_full_key_lengths"]),
                    "shape": [64, plan["width"]], "representation_sha256": plan_hash,
                    "token_sha256": hashlib.sha256(np.asarray(tokens, dtype=str).tobytes()).hexdigest(),
                    "parent_sampling_receipt": sha(ref / "complete.json") if ref is not None else None,
                    "retains_training_gt_for_existing_BC_loss_only": split == "TRAIN",
                    "adapters_loaded": False}
        write_json(temp / "complete.json", metadata)
        temp.rename(dest)
        print(json.dumps(metadata), flush=True)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=TASK / "runtime/corpus-raw")
    parser.add_argument("--split", choices=COUNTS, nargs="+", required=True)
    args = parser.parse_args()
    output = runtime_path(args.out)
    output.mkdir(exist_ok=True, parents=True)
    for split in args.split:
        emit(runtime_path(args.features), output, split, args.reference)


if __name__ == "__main__":
    main()
