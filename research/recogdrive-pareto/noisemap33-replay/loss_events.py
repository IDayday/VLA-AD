"""R33 loss accounting. Pure NumPy, aligned R32 audit arrays only.

events(old, new, request) and fresh_events(...) return slot fields.
scene_events(old, new) returns scene fields, never multiplied by 16.
All fields are additive. Grouping, denominator choice and inference are external.
"""
from itertools import product

import numpy as np


REQUEST = np.arange(8)[None, :, None]
COMPONENTS = ("NC", "DAC", "progress", "TTC", "comfort", "direction")


def _flags(y, request):
    passed = y[..., 7] == 1
    match = y[..., 8] == request
    high = y[..., 0] >= .90
    return {"W": passed & match, "W90": passed & match & high, "S90": high}


def _transition(old, new):
    return {"old": old, "new": new, "kept": old & new,
            "lost": old & ~new, "added": ~old & new}


def events(old, new, request=REQUEST):
    """Each input [N,8,2,9], request broadcastable to [N,8,2]."""
    before, after = _flags(old, request), _flags(new, request)
    out = {"S_old": old[..., 0], "S_new": new[..., 0]}
    for name, a in before.items():
        b = after[name]
        trans = _transition(a, b)
        out.update({name + "_" + key: value for key, value in trans.items()})
        # Other draw = second key for the SAME intent, never another intent.
        other = b[..., ::-1]
        out[name + "_lost_other_hit"] = trans["lost"] & other
        out[name + "_lost_both_miss"] = trans["lost"] & ~other
        out[name + "_lost_other_added"] = trans["lost"] & other & ~a[..., ::-1]
        out[name + "_lost_other_kept"] = trans["lost"] & other & a[..., ::-1]
        out[name + "_kept_other_hit"] = trans["kept"] & other
        out[name + "_old_repeat"] = a & a[..., ::-1]
        out[name + "_old_repeat_hit"] = out[name + "_old_repeat"] & b

    old90, lost = before["W90"], out["W90_lost"]
    bits = (after["S90"], new[..., 7] == 1, new[..., 8] == request)
    for s, p, m in product((0, 1), repeat=3):
        out[f"W90_s{s}p{p}m{m}"] = old90 & (bits[0] == s) & (bits[1] == p) & (bits[2] == m)

    # Gate thresholds from R32 cache8._passed. Progress is not a gate.
    for col, name in enumerate(COMPONENTS, start=1):
        if name != "progress":
            out["W90_lost_fail_" + name] = lost & (new[..., col] < .999999)
        out["W90_lost_" + name + "_old"] = np.where(lost, old[..., col], 0.)
        out["W90_lost_" + name + "_new"] = np.where(lost, new[..., col], 0.)
    for key in ("kept", "lost", "added"):
        mask = out["W90_" + key]
        out["W90_" + key + "_S_old"] = np.where(mask, old[..., 0], 0.)
        out["W90_" + key + "_S_new"] = np.where(mask, new[..., 0], 0.)
    return out


def scene_events(old, new):
    """Per-scene events from [N,8,2,9]. Identity of the repeated class matters."""
    before, after = _flags(old, REQUEST), _flags(new, REQUEST)
    out = {}
    for name, a in before.items():
        b = after[name]
        rep_old, rep_new = a.all(-1), b.all(-1)
        hit_old, hit_new = a.any(-1), b.any(-1)
        for title, old_set, new_set in (("repeat", rep_old, rep_new),
                                        ("hit", hit_old, hit_new)):
            for key, mask in _transition(old_set, new_set).items():
                out[f"{name}_{title}_{key}_n"] = mask.sum(-1)
        out[name + "_repeat_partial_n"] = (rep_old & hit_new & ~rep_new).sum(-1)
        out[name + "_repeat_blank_n"] = (rep_old & ~hit_new).sum(-1)
        out[name + "_other_hit_n"] = ((a & ~b) & b[..., ::-1]).sum((-2, -1))
        out[name + "_other_only_n"] = (hit_old & hit_new & ~(a & b).any(-1)).sum(-1)
        for key, mask in _transition(rep_old[:, 0], rep_new[:, 0]).items():
            out[f"{name}_repeat_stop_{key}"] = mask
        for prefix, skip in (("", 0), ("nostop_", 1)):
            x, y = rep_old[:, skip:], rep_new[:, skip:]
            multiple = _transition(x.sum(-1) >= 2, y.sum(-1) >= 2)
            for key, mask in multiple.items():
                out[f"{name}_{prefix}any2_{key}"] = mask
            same = (x & y).sum(-1) >= 2
            out[f"{name}_{prefix}any2_same"] = same
            out[f"{name}_{prefix}any2_replaced"] = multiple["kept"] & ~same
    return out


def fresh_events(old, new, fresh):
    """Evaluate old-key losses with additional independent, same-request draws.

    old, new [N,8,2,9], fresh [N,8,K,9] from new model. The caller uses fresh
    observations with keys disjoint from the paired panel. Returns [N,8,2]
    fields conditional on each lost slot, not unique scene/request totals.
    """
    before, after = _flags(old, REQUEST), _flags(new, REQUEST)
    probe = _flags(fresh, REQUEST)
    out = {}
    for name, a in before.items():
        lost = a & ~after[name]
        other = after[name][..., ::-1]
        n = probe[name].sum(-1, keepdims=True)
        hit = n > 0
        prefix = f"fresh_{name}_lost_"
        out[prefix + "hit"] = lost & hit
        out[prefix + "miss"] = lost & ~hit
        out[prefix + "draws"] = lost * fresh.shape[-2]
        out[prefix + "successes"] = lost * n
        out[prefix + "other_hit"] = lost & other & hit
        out[prefix + "both_miss_hit"] = lost & ~other & hit
        out[prefix + "repeat_hit"] = lost & a[..., ::-1] & hit
    return out
