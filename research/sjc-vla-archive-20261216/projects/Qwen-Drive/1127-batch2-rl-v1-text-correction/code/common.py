"""Frozen first-batch inputs and second-batch receipt paths."""
from pathlib import Path
import sys

TASK = Path(__file__).resolve().parents[1]
BATCH = TASK.parent / "1126-batch1-baseline"
INTEGRATION = TASK.parent / "1125-qwen_drive_integration"
FORMAL = BATCH / "work/sdk20-rerun"
WORK = TASK / "work"
sys.path.insert(0, str(BATCH / "code"))
from batch_contract import MAIN_SEED, SEEDS, read, sha256, write

from functools import lru_cache
import gzip
import itertools
import json

from batch_contract import atomic, exclusive


def case_for(token):
    if len(token) != 16 or any(c not in "0123456789abcdef" for c in token):
        raise ValueError("Expected a NAVSIM token")
    return read(WORK / "cases" / f"{token}.json")


@lru_cache(maxsize=32)
def prediction(file, line, sample_id):
    with gzip.open(file, "rt") as stream:
        row = json.loads(next(itertools.islice(stream, line, line + 1)))
    if row["sample_id"] != sample_id:
        raise ValueError("Prediction index does not match original trace")
    return row


def original(case, seed=MAIN_SEED):
    return prediction(**case["predictions"][str(seed)])
