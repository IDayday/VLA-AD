"""Bind official NavHard rollout rows to lossless scene tokens."""

import argparse
from collections import Counter
import csv
import gzip
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from source import TASK
from train import atomic_file, json_file


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def bind(directory):
    directory = directory.resolve(strict=True)
    if not directory.is_relative_to(TASK / "runtime"):
        raise ValueError("Expected a candidate4 runtime directory")
    official = directory / "complete.json"
    result = json.loads(official.read_text())
    if ((result["status"], result["protocol"], result["split"], result["scenes"], result["groups"])
            != ("complete", "navhard", "NAVHARD", 5912, 225) or not result["full_split_covered"]):
        raise ValueError("Expected the completed full native two-stage result")

    source = TASK / "runtime/corpus-lossless/NAVHARD/token.npy"
    tokens = np.sort(np.load(source, allow_pickle=False).astype(str))
    if len(set(tokens)) != 5912 or Counter(map(len, tokens)) != {16: 450, 17: 5462}:
        raise ValueError("Unexpected lossless NavHard token roster")
    legacy = directory / "tokens.npy"
    if (digest(legacy) != result["tokens_sha256"]
            or not np.array_equal(np.load(legacy, allow_pickle=False), tokens.astype("U16"))):
        raise ValueError("Original rollout order differs from the canonical token order")

    rows = tokens.tolist()
    identity = set(rows)
    files = {}
    for model, metrics in result["models"].items():
        summary = directory / model / "per-scene.csv.gz"
        states = directory / model / "states.npy"
        submission = result["predictions"][model]
        submitted = Path(submission["file"])
        if (digest(submitted) != submission["sha256"] or set(json.loads(submitted.read_text())) != identity
                or any(digest(directory / model / name) != metrics["files_sha256"][name]
                       for name in (summary.name, states.name))):
            raise ValueError(f"Unverified official files for {model}")
        with gzip.open(summary, "rt", newline="") as stream:
            if [row["token"] for row in csv.DictReader(stream)] != rows:
                raise ValueError(f"Native score CSV lost full-width keys for {model}")
        if np.load(states, allow_pickle=False, mmap_mode="r").shape[0] != len(rows):
            raise ValueError(f"Missing rollout rows for {model}")
        files[model] = metrics["files_sha256"]

    full = directory / "tokens-lossless.npy"
    atomic_file(full, lambda stream: np.save(stream, tokens.astype("U17"), allow_pickle=False))
    receipt = {"status": "NAVHARD_NATIVE_ROLLOUT_ROW_IDS_VERIFIED", "scenes": len(rows), "groups": result["groups"],
               "official_receipt_sha256": digest(official), "canonical_token_sha256": digest(source),
               "legacy_tokens_sha256": digest(legacy), "lossless_tokens_sha256": digest(full),
               "states_and_scores_sha256": files}
    json_file(directory / "lossless-row-binding.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(bind(parser.parse_args().directory), sort_keys=True), flush=True)
