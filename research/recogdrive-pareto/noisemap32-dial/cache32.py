"""CPU-only, fixed counters from cached scores. Only counts.json is public.

python cache32.py --out /private/run/cache
Use the final 16 key positions of each grid. Each reassignment consumes each
position once per scene, independently of the pre-generation router. The
permutation control relabels the eight request blocks within a scene, retaining
both executions, their actual behavior labels and rewards, and the same pi.
The 100 assignments reuse scenes and scores; they are not additional samples.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from eval32 import design, fields, joint_sums


REPEATS = 100
SEED = 320032
SOURCES = (
    ("dev_D0", "NEW", "pool/D0/scored.npz", 128, 0),
    ("dev_neg", "NEW", "pool/neg/scored.npz", 128, 0),
    ("train_D0", "R27", "p2/D0.npz", 0, 1),
    ("train_neg", "R27", "p2/neg.npz", 0, 1),
)


def slot_sums(pairs, pi, z):
    data = joint_sums(pairs, pi, z)
    cols = fields(pairs, np.arange(8)[None, :, None])
    idx = np.arange(len(z))
    for name in ("S", "F", "W", "W90", "WS"):
        v = cols[name]
        data["slots_" + name] = v.sum((1, 2), dtype=np.float64)
        data["top_" + name] = v[idx, z].sum(1, dtype=np.float64)
    return data


def count_grid(y, pi, groups, multi, panel):
    n = len(pi)
    z = pi.argmax(1)
    totals = {"original": {}, "permuted": {}}
    idx = np.arange(n)[:, None, None]
    labels = np.arange(8)[None, :, None]
    for r in range(REPEATS):
        rng = np.random.default_rng([SEED, panel, r])
        keys = rng.permuted(np.broadcast_to(np.arange(16), (n, 16)), axis=1)
        pairs = y[idx, keys.reshape(n, 8, 2), labels]
        shuffle = rng.permuted(np.broadcast_to(np.arange(8), (n, 8)), axis=1)
        control = pairs[np.arange(n)[:, None], shuffle]
        for mode, batch in (("original", pairs), ("permuted", control)):
            for k, v in slot_sums(batch, pi, z).items():
                if k not in totals[mode]:
                    totals[mode][k] = np.zeros(n, dtype=np.float64)
                totals[mode][k] += v

    counts = []
    for log in np.unique(groups):
        mask = groups == log
        for stratum, active in (("all", mask), ("multi", mask & multi),
                                ("single", mask & ~multi)):
            frames = int(active.sum())
            trials = frames * REPEATS
            for mode, values in totals.items():
                counts.append(dict(log=int(log), stratum=stratum, stage=mode,
                                   n=frames, joint_den=trials, slots_den=16*trials,
                                   top_den=2*trials,
                                   sums={k: float(v[active].sum()) for k, v in values.items()}))
    return counts


def panel_counts(var, path, start, panel):
    with np.load(Path(os.environ[var]) / path, allow_pickle=False) as archive:
        rows = archive["row"][start:]
        pi = archive["pi"][start:].astype(np.float64)
        y = archive["y"][start:, -16:]
    anon = np.unique(design("group"), return_inverse=True)[1].reshape(-1)
    multi = design("support")[rows].astype(bool).sum(1) >= 2
    return dict(status="done", n=len(rows), stream=panel,
                counts=count_grid(y, pi, anon[rows], multi, panel))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    dest = parser.parse_args().out
    os.umask(0o077)
    dest.mkdir(parents=True, exist_ok=True)
    panels = {}
    for name, var, path, start, panel in SOURCES:
        try:
            panels[name] = panel_counts(var, path, start, panel)
        except (KeyError, OSError, ValueError, IndexError, EOFError) as exc:
            panels[name] = dict(status="blocked", inputs=[var, "P1"],
                                error_type=type(exc).__name__)
    report = dict(seed=SEED, assignments=REPEATS, key_positions="last 16",
                  units="raw sums across assignments; S and WS on 0-1 scale",
                  router="cached model pi, greedy first argmax fixed before assignment",
                  permutation="eight request blocks, paired draws stay together",
                  denominators={"slots_*": "slots_den", "top_*": "top_den",
                                "other": "joint_den", "unique_frames": "n"},
                  simulated=0, panels=panels)
    with (dest / "counts.tmp").open("w") as f:
        json.dump(report, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    (dest / "counts.tmp").replace(dest / "counts.json")


if __name__ == "__main__":
    main()
