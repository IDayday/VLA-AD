"""Reuse the frozen query protocol on disjoint logs. Only the frame roster changes."""

import argparse
from pathlib import Path
from unittest.mock import patch
from subset import subset


def run(mode, out, model, workers):
    if mode == "collect":
        import extension_bank as impl

        with patch.object(impl, "extra", subset):
            impl.run(out, model, 100, workers, False)
    else:
        import extra_recheck as impl

        with patch.object(impl, "extra", subset):
            impl.replay(out / "extra", model, workers)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("collect", "check"))
    p.add_argument("out", type=Path)
    p.add_argument("model", choices=("D0", "neg"))
    p.add_argument("--workers", type=int, default=9)
    run(**vars(p.parse_args()))
