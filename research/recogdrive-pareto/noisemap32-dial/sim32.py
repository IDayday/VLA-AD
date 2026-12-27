"""CPU worker. Match R27 label.execute using the original V1 simulator."""
import json
import lzma
import os
from pathlib import Path
import sys

import numpy as np
from runtime32 import settings


def init_cpu():
    global rows, replay, classify, _passed, _relative, exact_array
    root = Path(os.environ["P"])
    sys.path[:0] = [str(root/d) for d in (
        "noisemap19-intent-learning","code/noisemap19","code/b14","code")]
    import replay
    from maneuvers import classify
    from cache8 import _passed, _relative
    rows = json.loads((Path(os.environ["BANK_ROOT"])/"meta/train103.json").read_text())
    replay.init()
    profile = settings() if os.environ.get("R32_TASK")=="train" else {}
    exact_array = bool(profile.get("exact_array_conversion",False))
    if profile.get("prune_disjoint_polygon_envelopes",False):
        from broadphase import PDMDrivableMap,nearby
        PDMDrivableMap.points_in_polygons = nearby


def score(item):
    i, plans = item
    buf = lzma.decompress(replay.retry(lambda: replay.metric(rows[i]).read_bytes()))
    m, w, c = replay.sim(buf, plans, exact_array)
    ego = c.ego_state.rear_axle
    labels = classify(_relative(w,[ego.x,ego.y,ego.heading]))
    return np.column_stack((m, _passed(m), labels))

