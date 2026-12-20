"""Revisit speed-path discrepancies, preserving the original simulator as the training source."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from held_contrasts import SEEDS, MODELS
from train_pairs import replay, fetch, inputs, _passed, _relative, classify


def label(scores, track, c):
    pos = c.ego_state.rear_axle
    y = classify(_relative(track, [pos.x, pos.y, pos.heading]))
    return np.column_stack([scores, _passed(scores), y])


def run(root):
    replay.init()
    ids, _ = inputs(50)
    out = {}
    for m in MODELS:
        for s in SEEDS:
            folder = root / m / str(s)
            rows = []
            for part in range(25, 1601, 25):
                name = folder / f"step-{part:04}.npz"
                side = json.loads(name.with_suffix(".json").read_bytes())
                if not side["different_fast_check"]:
                    continue
                with np.load(name) as d:
                    idx = np.argwhere(d["checks"][..., 1])
                    assert len(idx) == side["different_fast_check"]
                    for a, b in idx:
                        raw = fetch(ids[d["idx"][a, b]])
                        plans = d["plans"][a, b]
                        orig, track, base = replay.sim(raw, plans, False)
                        ref = label(orig, track, base)
                        truth = d["table"][a, :, b].reshape(-1, 9)
                        np.testing.assert_allclose(ref, truth, atol=1e-12, rtol=1e-12)
                        with patch.object(
                            replay.PDMDrivableMap, "points_in_polygons", replay.nearby
                        ):
                            scores, path, c = replay.sim(raw, plans, True)
                        fast = label(scores, path, c)
                        rows.append(
                            dict(
                                original=float(np.max(np.abs(ref - truth))),
                                speed_score=float(np.max(np.abs(scores - orig))),
                                speed_track=float(np.max(np.abs(path - track))),
                                F_disagreements=int((ref[:, 7] != fast[:, 7]).sum()),
                                label_disagreements=int(
                                    (ref[:, 8] != fast[:, 8]).sum()
                                ),
                            )
                        )
            out[m + "-" + str(s)] = rows
    (root / "speed.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    rows = [v for r in out.values() for v in r]
    if rows:
        print(len(rows), {k: max(o[k] for o in rows) for k in rows[0]})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
