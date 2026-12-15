"""Extend the frozen clean label panel while retaining all completed 4k rows."""

import argparse
from pathlib import Path
from time import monotonic
from uuid import uuid4

import clean_bank as bank
from clean_bank_api import CleanLabels
import numpy as np


def prepare():
    data = bank.score.read(bank.DATA)
    train = [data["rows"][i] for i in data["indices"]["TRAIN"]]
    prefix = bank.score.read(bank.ROOT / "TRAIN-4k.json")
    expanded = [row["token"] for row in bank.stratified(train, 20000)]
    membership = set(expanded)
    if expanded[:4000] != prefix["tokens"] or len(expanded) != len(membership):
        raise ValueError("20k TRAIN population does not strictly extend the frozen 4k")
    identities = {name: {"split": "TRAIN", "seed": bank.SEED, "tokens": tokens}
                  for name, tokens in (("TRAIN-20k", expanded), ("TRAIN-add16k", expanded[4000:]))}
    for name, identity in identities.items():
        path = bank.ROOT / f"{name}.json"
        if path.is_file() and bank.score.read(path) != identity:
            raise ValueError(f"Existing {name} population changed")
        bank.score.dump(path, identity)
    bank.score.dump(bank.EVIDENCE / "expanded-panel.json", {
        "seed": bank.SEED, "original_rows": 4000, "added_rows": 16000, "total_rows": 20000,
        "recordings": len({row["session"] for row in train if row["token"] in membership}),
        "first_4000_sha256": bank.score.digest(bank.ROOT / "TRAIN-4k.json"),
        "extension_sha256": bank.score.digest(bank.ROOT / "TRAIN-add16k.json"),
        "panel_sha256": bank.score.digest(bank.ROOT / "TRAIN-20k.json"),
    })


def combine(version):
    t = monotonic()
    source = [CleanLabels(bank.ROOT / f"{version}-{suffix}", verify_hashes=True) for suffix in ("TRAIN-4k", "TRAIN-add16k")]
    first, second = source
    keys = ("version", "split", "codebook_sha256", "candidates_sha256", "source", "interval")
    if any(first.seal[k] != second.seal[k] for k in keys) or first.metric_names != second.metric_names:
        raise ValueError("Expanded supervision must share every physical, numerical and target identity")
    ordering = first.tokens.tolist() + second.tokens.tolist()
    expected = bank.score.read(bank.ROOT / "TRAIN-20k.json")["tokens"]
    if len(first) != 4000 or len(second) != 16000 or expected != ordering or len(set(ordering)) != 20000:
        raise ValueError("TRAIN 20k union coverage mismatch")
    root = bank.ROOT / f"{version}-TRAIN-20k"
    root.mkdir(parents=True, exist_ok=True)
    identity = {k: first.seal[k] for k in keys} | {"merged_parts": [
        {"path": str(part.root), "seal_sha256": bank.score.digest(part.root / "seal.json"),
         "completion_sha256": bank.score.digest(part.root / "complete.json")} for part in source],
        "panel_sha256": bank.score.digest(bank.ROOT / "TRAIN-20k.json")}
    if (root / "seal.json").is_file() and bank.score.read(root / "seal.json") != identity:
        raise ValueError("20k output previously bound to other source files")
    bank.score.dump(root / "seal.json", identity)
    files = {}
    for key, attribute in (("token", "tokens"), ("candidate_ids", "candidate_ids"), ("metrics", "metrics")):
        a, b = [getattr(part, attribute) for part in source]
        path = root / f"{key}.npy"
        tmp = root / f".{key}.{uuid4().hex}.npy"
        try:
            shape = (len(ordering), *a.shape[1:])
            value = np.lib.format.open_memmap(tmp, mode="w+", shape=shape, dtype=a.dtype)
            value[:len(a)] = a
            value[len(a):] = b
            value.flush()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        files[key] = {"path": path.name, "shape": shape, "sha256": bank.score.digest(path)}
    bank.score.dump(root / "complete.json", {"coverage": len(ordering), "metrics": first.metric_names, "split": "TRAIN",
        "version": version, "candidate_count": bank.K, "files": files, "seal_sha256": bank.score.digest(root / "seal.json"),
        "existing_candidate_labels_reused": len(first) * bank.K, "added_candidate_labels": len(second) * bank.K,
        "native_verified": sum(part.proof["native_verified"] for part in source),
        "max_native_error": max(part.proof["max_native_error"] for part in source), "join_seconds": monotonic() - t})
    print(f"{version}: independently verified and joined 4000 + 16000 TRAIN scenes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "combine"))
    parser.add_argument("--version", choices=("v2.2", "v1.1"))
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare()
    elif args.version is None:
        parser.error("--version is required to combine")
    else:
        combine(args.version)
