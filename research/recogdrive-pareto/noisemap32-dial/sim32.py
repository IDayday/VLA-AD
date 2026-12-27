"""CPU worker. Match R27 label.execute using the original V1 simulator."""
import json
import lzma
import os
from pathlib import Path
import sys

import numpy as np


def init_cpu():
    global rows, replay, classify, _passed, _relative
    root = Path(os.environ["P"])
    sys.path[:0] = [str(root/d) for d in (
        "noisemap19-intent-learning","code/noisemap19","code/b14","code")]
    import replay
    from maneuvers import classify
    from cache8 import _passed, _relative
    rows = json.loads((Path(os.environ["BANK_ROOT"])/"meta/train103.json").read_text())
    replay.init()


def score(item):
    i, plans = item
    buf = lzma.decompress(replay.retry(lambda: replay.metric(rows[i]).read_bytes()))
    m, w, c = replay.sim(buf, plans, False)
    ego = c.ego_state.rear_axle
    labels = classify(_relative(w,[ego.x,ego.y,ego.heading]))
    return np.column_stack((m, _passed(m), labels))

