"""Reconstruct selected comparisons between fast path and reference, never write tokens."""
import sys, os, json, lzma
from pathlib import Path
from unittest.mock import patch
import numpy as np
from online_score import scenes, replay, _passed, _relative, classify


def verify(src, dst, scope):
    rows = scenes("train", None)
    replay.init()
    stats = dict(
        checked=0,
        poses=0,
        max_score_abs=0.0,
        max_track_abs=0.0,
        nonidentical_score=0,
        nonidentical_track=0,
        F_changes=0,
        label_changes=0,
        max_used_score_error=0.0,
        fallback_count=0,
        max_group_abs=0.0,
        split_prefix=False,
    )
    for name in src:
        with np.load(name) as d:
            mask = d["check"][..., 2].astype(bool)
            stats["fallback_count"] += int(mask.sum())
            if scope == "first":
                mask[0, :] = True
            for t, i in zip(*mask.nonzero()):
                r = rows[d["idx"][t, i]]
                p = d["plan"][t, :, i].reshape(-1, 8, 3)
                raw = lzma.decompress(
                    replay.retry(lambda: replay.metric(r).read_bytes())
                )
                with patch.object(
                    replay.PDMDrivableMap, "points_in_polygons", replay.nearby
                ):
                    m, x, c = replay.sim(raw, p, True)
                ref, y, _ = replay.sim(raw, p, False)
                o = c.ego_state.rear_axle

                def labels(v):
                    return classify(_relative(v, [o.x, o.y, o.heading]))

                stats["checked"] += 1
                stats["poses"] += len(p)
                stats["max_score_abs"] = max(
                    stats["max_score_abs"], float(np.abs(m - ref).max())
                )
                stats["max_track_abs"] = max(
                    stats["max_track_abs"], float(np.abs(x - y).max())
                )
                stats["nonidentical_score"] += int(not np.array_equal(m, ref))
                stats["nonidentical_track"] += int(not np.array_equal(x, y))
                stats["F_changes"] += int((_passed(m) != _passed(ref)).sum())
                stats["label_changes"] += int((labels(x) != labels(y)).sum())
                used = d["score"][t, :, i].reshape(-1, 9)
                stats["max_used_score_error"] = max(
                    stats["max_used_score_error"],
                    float(np.abs(used[:, :7] - ref).max()),
                )
                np.testing.assert_allclose(used[:, :7], ref, atol=1.0e-6, rtol=1.0e-6)
                np.testing.assert_array_equal(used[:, 7], _passed(ref))
                np.testing.assert_array_equal(used[:, 8], labels(y))
                if stats["checked"] == 1:
                    separate = np.concatenate(
                        [replay.sim(raw, q, False)[0] for q in np.split(p, 4)]
                    )
                    stats["max_group_abs"] = float(np.abs(ref - separate).max())
                    stats["split_prefix"] = True
                    np.testing.assert_allclose(ref, separate, atol=1.0e-6, rtol=1.0e-6)
    print(stats, flush=True)
    dst.write_text(json.dumps(stats, allow_nan=False, indent=2))


if __name__ == "__main__":
    verify([Path(f) for f in sys.argv[3:]], Path(sys.argv[2]), sys.argv[1])
