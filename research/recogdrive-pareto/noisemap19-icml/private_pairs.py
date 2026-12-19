"""Read-only archive adapter. No writes to old RUN_ROOT. Outputs aggregate JSON only.

Needs the private NPZ files of 2764f87. See SERVER_CODEX.md, not an inference job.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

from mechanisms import grid_types

HERE = Path(__file__).resolve().parent


def joint_report(raw, passed, known, gains, groups):
    """Arrays [trial, gain]. Disjoint 5-way states for every paired observation."""
    assert raw.shape == passed.shape == known.shape == (len(groups), len(gains))
    assert not (raw & ~known).any()
    assert len(set(gains)) == len(gains)
    i, j = gains.index(.75), gains.index(1.)
    key = np.where(known, raw.astype(int) * 2 + passed.astype(int), 4)
    trans = np.bincount(key[:, i] * 5 + key[:, j], minlength=25).reshape(5, 5)
    complete = known.all(1)
    kinds = grid_types(raw[complete], passed[complete], i)
    names, counts = np.unique(kinds, return_counts=True)
    joint = raw & passed
    # Oracle for the archived metric (unknown predictions scored as failures).
    per_log = []
    for g in np.unique(groups):
        v = joint[groups == g]
        per_log.append([int(len(v)), int(v[:, i].sum()), int(v[:, j].sum()),
                        int(v.any(1).sum())])
    return dict(n=len(raw), gains=gains, raw=raw.sum(0).tolist(), joint=joint.sum(0).tolist(),
                any_unknown=int((~complete).sum()), known_grid=dict(zip(names.tolist(), counts.tolist())),
                oracle_unknown_as_miss=int(joint.any(1).sum()),
                order=["miss_fail", "miss_pass", "hit_fail", "hit_pass", "unknown"],
                transitions_075_rows_to_1_cols=trans.tolist(),
                logs_n_J075_J1_any=per_log)


def load_shards(d, folder, rr, keys):
    files = sorted(folder.glob("*.npz"))
    assert len(files) == 16
    parts = []
    for f in files:
        with np.load(f, allow_pickle=False) as a:
            parts.append({k: a[k] for k in ("idx", "token", *keys)})
    return d.join(parts, rr)


def controls(d, split, expected):
    extra = split == "extra"
    r = d.rows(extra)
    ix = np.arange(len(r)) if extra else d.split()[split]
    rr = [r[i] for i in ix]
    a = {k: v[ix] for k, v in d.cache(extra).items()}
    path = d.out3 / "study" / split
    settings = d.get(path / "settings.json")
    assert settings[0] == ["base", 0]
    data = load_shards(d, path, rr, ("feat", "score", "xy", "lane", "v", "err"))
    assert data["err"].max() < .001 and np.array_equal(data["v"], a["v"])
    code = data["feat"][:, :, 20:]
    sem = (a["known"].reshape(-1, 2, 2).all(-1)
           & (a["m"][:, ::2] != a["m"][:, 1::2])
           & (np.linalg.norm(code[:, ::2] - code[:, 1::2], axis=-1) > 0))
    mask = np.broadcast_to(sem.repeat(2, 1)[:, None, None, :], (len(rr), 3, 4, 4))
    groups = np.broadcast_to(d.logs(rr)[1][:, None, None, None], mask.shape)[mask]
    samples = []
    for index, (label, gain) in enumerate(settings):
        if label not in ("base", "explicit_valid"):
            continue
        start = 0 if index == 0 else 1 + 3 * (index - 1)

        def select(name):
            x = data[name]
            z = x.reshape(len(rr), 4, -1, 4, *x.shape[2:]).swapaxes(1, 2)
            assert z.shape[1] == 1 + 3 * (len(settings) - 1)
            return z[:, start:start+3] if index else z[:, :1].repeat(3, axis=1)

        lab = d.mode(select("xy"), a["v"][:, None, None, None], select("lane"))
        hit = (lab >= 0) & (lab == a["m"][:, None, None, :])
        samples.append((gain, hit[mask], d.ok(select("score"))[mask], (lab >= 0)[mask]))
    samples.sort(key=lambda x: x[0])
    gains = [item[0] for item in samples]
    out = joint_report(*(np.stack(seq, axis=1) for seq in list(zip(*samples))[1:]),
                       gains, groups)
    assert out["n"] == expected["n"]
    for g in (.5, .75, 1.):
        k = gains.index(g)
        assert [out["raw"][k], out["joint"][k]] == expected[str(g)][::2]
    return out


def redraw(d, f, split, expected):
    extra = split == "extra"
    rr, a = d.rows(extra), d.cache(extra)
    data = load_shards(d, d.root / "P2/P2.1" / split, rr, ("xy", "lane", "score", "delta"))
    assert data["delta"].max() < .001
    mask = a["known"]
    results = {}
    for arm in ("D0", "NS", "N0"):
        xy, lane, score = [f.pull(data[k], 3, f.arms.index(arm)) for k in ("xy", "lane", "score")]
        lab = d.mode(xy, a["v"][:, None, None], lane)
        hit = (lab >= 0) & (lab == a["m"][:, :, None]) & d.ok(score)
        num = hit.sum(-1)
        values = num[mask]
        assert [int(values.sum()), 16*len(values), int((values > 0).sum()),
                int((values >= 12).sum()), len(values)] == expected[arm]["counts"]
        results[arm] = np.stack([num / 16, num > 0, num >= 12, num*(16-num)/120])
    out = {}
    ci = d.bootstrap(rr)
    for arm, v in results.items():
        out[arm] = [float(x[mask].mean()) for x in v]
    for arm in ("NS", "N0"):
        delta = results[arm] - results["D0"]
        out[arm+"-D0"] = [ci(x, mask) if not extra else float(x[mask].mean()) for x in delta]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=("redraw", "controls"))
    p.add_argument("--extra", action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Do not use optimized Python. Assertions protect joins.")
    private = Path(os.environ["ARCHIVE_ROOT"]).resolve(strict=True)
    os.environ["RUN_ROOT"] = str(private)
    os.environ["K"] = str(HERE.parent / "noisemap19-followup")
    sys.path.insert(0, str(HERE.parent / "noisemap19-results" / "src"))
    import design as d
    import readfactor as f
    expected = json.loads((HERE / "derived.json").read_text())
    if args.job == "redraw":
        part = "extra" if args.extra else "full"
        out = redraw(d, f, part, expected["redraw_all_S"][part])
    else:
        part = "extra" if args.extra else "test"
        out = controls(d, part, expected["explicit_semantic"][part])
    print(json.dumps({args.job: {part: out}}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
