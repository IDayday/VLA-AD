"""Run the unchanged common-noise curve sampler on the 31-log replication."""

from pathlib import Path
import argparse
from unittest.mock import patch
import curve
from pilot_pool import run
from test_panel import design


def expand(args):
    ids, g = design()
    tokens, old = curve.cohort()
    assert not set(ids) & {row for row, _, _ in old}
    assert len(set(g)) == 31 and len(ids) == 992
    panel = [(i, 2, 0) for i in ids]
    with patch.object(curve, "cohort", return_value=(tokens, panel)):
        run(args, subdir="repeat")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("rank", type=int)
    p.add_argument("world", type=int)
    p.add_argument("tags", nargs="+")
    expand(p.parse_args())
