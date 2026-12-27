"""Exact paired counts under D0-command exclusion, from private R32/R34 caches.

No model, new rollout, replay or fitted score. The post-tracking class is the
R32 label. Neither a trajectory change nor a new traffic world is observed.
"""
import argparse
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "noisemap33-replay"))

BASE = ("D0", *"ABCDEF")
G = ("G1", "G2")
KEYS = tuple(range(320101, 320107))
FIELDS = ("z", "alt_z", "blocked", "live", "alt_live")
WIT = "witnessed_primary_and_backup"


def aligned_g(path, rows):
    """Join by the private row number, never by the stored array order."""
    with np.load(path, allow_pickle=False) as src:
        where = {int(row): i for i, row in enumerate(src["row"])}
        try:
            ix = np.asarray([where[int(row)] for row in rows], dtype=int)
        except KeyError:
            raise ValueError("G panel does not cover the R32 evaluation panel") from None
        return {key: src[key][ix] for key in FIELDS}


def fields(record, block):
    """One event per scene and LIVE key. No key selection or forced-key input."""
    z, a = record["z"], record["alt_z"]
    x, y = record["live"], record["alt_live"]
    if x.shape != (len(block), len(KEYS), 9) or y.shape != x.shape:
        raise ValueError("switch expects six LIVE keys and nine R32 columns")
    if (not np.array_equal(record["blocked"], block) or (a == block).any()
            or not np.array_equal(z != a, z == block)):
        raise ValueError("mismatched D0 exclusion protocol")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("incomplete LIVE observations cannot count as failures")
    changed = np.broadcast_to((z != a)[:, None], x.shape[:2])
    out = {"changed": changed}
    for prefix, cmd, data in (("pre", z, x), ("post", a, y)):
        s = data[..., 0]
        blocked = data[..., 8] == block[:, None]
        match = data[..., 8] == cmd[:, None]
        passed = data[..., 7] == 1
        high = s >= .90
        qualified = passed & high
        terms = dict(S=s, S90=high, passed=passed, pass90=qualified, match=match,
                     W=match & passed, W90=match & qualified, blocked=blocked,
                     blocked_pass=blocked & passed, blocked_pass90=blocked & qualified,
                     allowed=~blocked, allowed_pass=~blocked & passed,
                     allowed_pass90=~blocked & qualified, blocked_S=s*blocked,
                     allowed_S=s*~blocked, W_S=s*(match & passed),
                     wrong_pass_S=s*(~match & passed), fail_S=s*~passed)
        out.update({prefix+"_"+k: v for k, v in terms.items()})
    pre, post = out["pre_blocked"], out["post_blocked"]
    different = x[..., 8] != y[..., 8]
    ds = out["post_S"] - out["pre_S"]
    out.update(delta_S=ds, different_class=different,
               changed_same_class=changed & ~different,
               changed_same_class_pass90=changed & ~different & out["post_pass90"],
               changed_same_class_no_score_drop=changed & ~different & (ds >= 0),
               changed_same_class_delta_S=ds*(changed & ~different),
               changed_other_class_delta_S=ds*(changed & different),
               blocked_to_blocked=pre & post, blocked_to_allowed=pre & ~post,
               allowed_to_blocked=~pre & post, allowed_to_allowed=~pre & ~post,
               blocked_to_allowed_pass=pre & out["post_allowed_pass"],
               blocked_to_allowed_pass90=pre & out["post_allowed_pass90"],
               changed_both_W=changed & out["pre_W"] & out["post_W"],
               changed_both_W90=changed & out["pre_W90"] & out["post_W90"])
    return out


def strata(panel, need, full):
    """All subsets use offline witnesses and/or requests before exclusion."""
    witness = panel.alt_ok
    masks = {"all": np.ones(len(witness), bool), WIT: witness}
    for label, names in (("common_need", BASE), ("common_need_all", full),
                         ("common_need_g", ("E", *G))):
        if set(names).issubset(need):
            masks[label] = witness & np.logical_and.reduce([need[k] for k in names])
    return masks


def coverage(panel, masks):
    return {label: {"frames": int(m.sum()), "keys": int(m.sum()*len(KEYS)),
                    "logs": int(len(np.unique(panel.logs[m])))} for label, m in masks.items()}


def key_subset(events, pick, prefix):
    """Store numerator and denominator of a pre-outcome subset per key."""
    keys = ("post_S", "post_allowed_pass", "post_allowed_pass90", "post_W90",
            "post_blocked", "post_blocked_pass90", "different_class")
    return {prefix+"_n": pick, **{prefix+"_"+k: pick*events[k] for k in keys}}


def paired(ref, cur):
    """Record same-scene/key intersections. 'Gain' always means cur beats ref."""
    out = {}
    for key in ("post_blocked", "post_blocked_pass90", "post_allowed_pass",
                "post_allowed_pass90", "post_W90", "changed_both_W90"):
        old, new = ref[key], cur[key]
        out.update({key+"_both": old & new, key+"_ref_only": old & ~new,
                    key+"_cur_only": ~old & new, key+"_neither": ~old & ~new})
    d = cur["post_S"] - ref["post_S"]
    out.update(delta_post_S=d, delta_pre_S=cur["pre_S"]-ref["pre_S"],
               cur_higher_S=d>0, cur_lower_S=d<0, equal_S=d==0)
    both = ref["pre_blocked"] & cur["pre_blocked"]
    out["both_pre_blocked_n"] = both
    for key in ("post_S", "post_allowed_pass", "post_allowed_pass90", "post_W90"):
        out["both_pre_blocked_ref_"+key] = both*ref[key]
        out["both_pre_blocked_cur_"+key] = both*cur[key]
    return out


def collect(panel, records, with_g):
    """Output is anonymous log sums with six original keys in fixed order."""
    names = BASE+G if with_g else BASE
    need = {name: records[name]["z"] == panel.block for name in names}
    masks = strata(panel, need, names)
    events = {name: fields(records[name], panel.block) for name in names}
    common_pre = np.logical_and.reduce([events[k]["pre_blocked"] for k in names])
    data = dict(schema="r35-switch-v1", panel=panel.name, seed=901931,
                epochs={name: 0 if name == "D0" else 20 for name in names},
                keys=KEYS, additional_feedback=0, stage="cache_only",
                scope="R32 post-tracking class proxy, unchanged traffic",
                common_need_arms=BASE, common_need_all_arms=names,
                coverage=coverage(panel, masks), arm_coverage={}, pair_coverage={},
                arms={}, pairs={})
    for name in names:
        own = dict(own_need=panel.alt_ok & need[name],
                   own_already=panel.alt_ok & ~need[name])
        data["arm_coverage"][name] = coverage(panel, own)
        f = events[name]
        data["arms"][name] = panel.group(
            {**f, **key_subset(f, common_pre, "all_pre_blocked")},
            masks={**masks, **own})
    # D0/A/E are SFT, pooled-RL and set-reward anchors. G2 vs G1 is separate.
    edges = [(ref, name) for ref in ("D0", "A", "E") for name in names
             if name != ref and not (name in ("D0", "A") and ref in ("A","E"))]
    if with_g:
        edges.append(("G1", "G2"))
    for ref, name in edges:
        label = ref+"__"+name
        shared = dict(pair_need=panel.alt_ok & need[ref] & need[name])
        data["pair_coverage"][label] = coverage(panel, shared)
        data["pairs"][label] = panel.group(paired(events[ref], events[name]),
                                          masks={**masks, **shared})
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=["dev", "extra"], required=True)
    parser.add_argument("--with-g", action="store_true")
    args = parser.parse_args(argv)
    os.umask(0o077)
    import panels
    from io33 import retry_io
    out = Path(os.environ["OUT35"]) / "public/switch"
    suffix = "with-g" if args.with_g else "base"
    path = out / f"{args.panel}-{suffix}.json.gz"
    if path.exists():
        print(f"reusing {path.name}")
        return 0
    try:
        panel = panels.Panel(args.panel)
        records = {k: panel.read(k, 0 if k == "D0" else 20) for k in BASE}
        if args.with_g:
            root = Path(os.environ["OUT34"]) / "private/seed901931/evaluation" / args.panel
            for name in G:
                src = root / name / "epoch20/scores.npz"
                records[name] = retry_io(lambda: aligned_g(src, panel.rows))
    except FileNotFoundError:
        print("waiting for the requested evaluation caches")
        return 75
    panels.save_json(path, collect(panel, records, args.with_g))
    print(f"wrote {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
