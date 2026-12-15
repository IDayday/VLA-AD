"""Compare each tensor and CPU preprocessing time on the selected real scenes."""
from statistics import median
import time

import torch
from alpamayo2_edge.config import Alpamayo2EdgeConfig
from assets import ROOT, CHECKPOINT, write
from data import Scenes, reference


def compare(expected, actual):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            compare(expected[key], actual[key])
    elif isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    else:
        assert actual == expected


torch.set_num_threads(1)
config = Alpamayo2EdgeConfig.from_pretrained(str(CHECKPOINT))
config._name_or_path = str(CHECKPOINT)
rows = []
for split, count in (("TRAIN", 30), ("TEST", 4)):
    original = reference.Scenes(config, split, smoke=True)
    fast = Scenes(config, split, smoke=True)
    for position in range(count):
        start = time.monotonic()
        expected = original.collate([original[position]])
        old_seconds = time.monotonic()-start
        start = time.monotonic()
        actual = fast.collate([fast[position]])
        new_seconds = time.monotonic()-start
        compare(expected, actual)
        row = dict(split=split, token=expected["tokens"][0], original=old_seconds, fast=new_seconds)
        rows.append(row)
        print(row, flush=True)
write(ROOT/"records/input-parity.json", dict(
    status="PASS", scenes=len(rows), original_median=median(row["original"] for row in rows),
    fast_median=median(row["fast"] for row in rows), results=rows,
))
