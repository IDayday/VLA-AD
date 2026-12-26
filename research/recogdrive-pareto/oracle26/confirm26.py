"""Independently replay selected adjacent plans through the one-stage V2 aggregation API."""

import json, sys, time
import numpy as np
import base26 as b
from base26 import W, H, load
from dynamics26 import rp
from merge26 import packed


def confirm():
    v = rp.v
    v.init()
    b.common()
    prev = packed(W / "gt.npz")["prev"]
    while "--follow" in sys.argv and not (H / "summary.json").exists():
        time.sleep(10)
    results = packed(W / "paths.npz")
    rng = np.random.default_rng(26)
    errors = []
    for method in ["full", "pdms_first", "balanced", "high", "matched"]:
        tab = results[method]
        samples = []
        for value in (0, 1):
            group = np.flatnonzero(tab[:, 2] == value)
            samples.extend(rng.choice(group, min(5, len(group)), replace=False))
        for i in samples:
            j = prev[i]
            assert j >= 0 and np.isfinite(tab[j, 0])

            def replay(k):
                return v.one((b.rows[k], {"pick": b.plan[int(tab[k, 0])]}))["pick"]

            df = v.pd.DataFrame([replay(j), replay(i)])
            link = v.infer_start_adjacent_mapping(df)
            assert link == {b.tokens[i]: b.tokens[j]}
            scored = v.compute_final_scores(v.create_scene_aggregators(link, df, v.steps))
            row = scored[scored.token == b.tokens[i]].iloc[0]
            assert row.two_frame_extended_comfort == tab[i, 2]
            errors.append(abs(float(row.score) - tab[i, 1]))
    result = load(H / "summary.json")
    print("checked selection links", len(errors), max(errors))
    assert max(errors) < 1.0e-6
    result["checks"].update(winner_links=len(errors), winner_max_abs=max(errors))
    (H / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    confirm()
