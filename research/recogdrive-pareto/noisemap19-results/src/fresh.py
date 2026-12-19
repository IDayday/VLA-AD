"""Use exact original Probe/Inverse under an isolated data and output root."""

import os
from pathlib import Path
import run

run.D = Path(os.environ["RUN_ROOT"]) / "extra"
rank = int(os.environ["LOCAL_RANK"])
import sys

for phase, name in [
    dict(base=("base", "base1"), inverse=("inverse", "inv2"))[sys.argv[1]]
]:
    out = run.D / name / "B"
    out.mkdir(exist_ok=True, parents=True)
    if not (out / f"{rank:02d}.npz").exists():
        run.process("B", phase, name, len(run.cohort("paired")), rank, 16)
