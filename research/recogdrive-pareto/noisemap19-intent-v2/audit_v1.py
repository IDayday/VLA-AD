"""Recompute excess request alignment and retry yield using public aggregates alone."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "noisemap19-intent-learning-results"
L = ROOT / "noisemap19-intent-labels"
ARMS = ("c2", "gt", "multi", "intent", "prior", "joint", "balanced")


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def response(m):
    m = np.asarray(m, float)
    n = m[0].sum()
    if m.shape != (8, 9) or not n or not np.allclose(m.sum(1), n):
        raise ValueError("Need counts for eight equal-size requests and a failure column")
    diag = np.diag(m[:, :8])
    by = (diag - (m[:, :8].sum(0)-diag)/7) / n
    success = diag.sum() / (8 * n)
    random = m[:, :8].sum() / (64 * n)
    return dict(observed=success, random=random, excess=success-random,
                delta_vs_other=by.tolist(), long=by[:4].mean(), lateral=by[4:].mean())


def compute():
    out = {}
    for arm in ARMS:
        seeds = [read(D / f"mf8-repeat-{s}" / arm / "summary.json")["metrics"]["natural"]
                 for s in (19, 37, 71)]
        matrix = np.stack([x["controlled_matrix"] for x in seeds])
        assert np.all(matrix.sum(2) == 263)
        fix = read(D / "mf8-repeat-19-key137" / arm / "summary.json")["metrics"]["natural"]
        st = next(r for r in rows(D / "same_weights_two_keys.csv")
                  if r["arm"] == arm and r["layer"] == "natural")
        out[arm] = dict(response=response(matrix.mean(0)),
                        by_seed=[response(m)["excess"] for m in matrix],
                        key137=response(fix["controlled_matrix"])["excess"],
                        repeatable_frames=int(st["two_both"]), possible_frames=int(st["multi"]),
                        zero_PDMS=[int(x["zero"]) for x in rows(D / "repeat_tail.csv")
                                   if x["arm"] == arm and x["layer"] == "natural"],
                        **{k: np.mean([s[k]["mean"] for s in seeds])
                           for k in ("hit", "pair", "single_PDMS", "single_F", "plan_hit")})
    # Descriptive 2 x 2 contrast. No per-frame data to form new paired intervals.
    interaction = {k: out["joint"][k] - out["intent"][k] - out["prior"][k] + out["multi"][k]
                   for k in ("hit", "pair", "single_PDMS", "single_F")}
    tab = np.array(read(L / "comparison.json")["map_vs_execution"])
    assert tab.sum() == 713163
    labels = {}
    for name, ids in (("long", [0, 1, 2, 3]), ("lane_proxy", [4, 6]), ("turn", [5, 7])):
        selected = tab[:, ids]
        labels[name] = dict(n=int(selected.sum()), exact=int(tab.diagonal()[ids].sum()),
                            map_long=int(selected[:4].sum()), map_lane=int(selected[[4, 6]].sum()),
                            exact_ratio=float(tab.diagonal()[ids].sum() / selected.sum()))
    cal = read(D / "calibration.json")["curve"][0]
    n = cal["n"]
    seen = [int(round(p*n)) for p in cal["empirical"]]
    assert seen == [50, 60, 75, 82, 93]
    retry = dict(n=n, cumulative=seen, predicted16=cal["predicted"][-1], measured16=seen[-1]/n,
                 second_after_miss=(seen[1]-seen[0])/(n-seen[0]),
                 next8_after_8fail=(seen[4]-seen[3])/(n-seen[3]),
                 homogeneous_at_observed_first=1 - (1 - seen[0]/n)**16)
    return dict(arms=out, interaction=interaction, label_crosswalk=labels, retry=retry)


if __name__ == "__main__":
    print(json.dumps(compute(), allow_nan=False, indent=2))
