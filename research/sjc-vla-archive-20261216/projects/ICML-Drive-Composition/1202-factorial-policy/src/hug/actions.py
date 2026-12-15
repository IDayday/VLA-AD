"""Apply the registered NAVSIM waypoint convention before HUGSIM's controller."""
from pathlib import Path
import os
import sys
import numpy as np

src = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("HUG_FACTOR_FROZEN", str(src)))
from operators import compose, intervention_bank


def submitted(il, rl, arm):
    a, b = [np.asarray(plan, dtype=float)[4::5] for plan in (il, rl)]
    if a.shape != (10, 3) or b.shape != (10, 3):
        raise ValueError("Each native Qwen head must provide ten 2 Hz poses")
    if arm == "ext_ab":
        plan = compose(a[:8], b[:8], extension=a[8:])
    elif arm == "ext_ba":
        plan = compose(b[:8], a[:8], extension=b[8:])
    else:
        plan = intervention_bank(a[:8], b[:8])[arm]
    lengths = {}
    for name, source in (("il", a), ("rl", b), ("submitted", plan)):
        travelled = np.linalg.norm(np.diff(source[:, :2], axis=0, prepend=np.zeros((1, 2))), axis=1).cumsum()
        lengths[name + "_4s_m"] = float(travelled[7])
        if len(travelled) >= 10:
            lengths[name + "_5s_m"] = float(travelled[9])
    return np.column_stack((-plan[:, 1], plan[:, 0])), lengths
