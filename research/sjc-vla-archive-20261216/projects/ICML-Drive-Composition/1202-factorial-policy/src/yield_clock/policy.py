"""Frozen one-sided retiming cap and unlabeled gating controls."""

from collections import defaultdict
import hashlib
import re

import numpy as np

from clock_policy import clock_bank, retimed

PREFIXES = ("slow down", "decelerate", "yield", "stop", "wait", "brake")
PREFIX = re.compile(r"^\s*(?:[*_`#>\-]+\s*)*(slow\s+down|decelerate|yield|stop|wait|brake)\b", re.IGNORECASE)
SPEED_BIN_EDGES = (1.0, 2.0, 4.0, 6.0, 8.0, 12.0)
SHUFFLE_SALT = "navsim-yield-clock-matched-current-speed-v1"
ARMS = ("aa", "bb", "anchored", "all_cap", "text_gate", "kinematic_gate", "shuffled_text")


def prefix(text):
    match = PREFIX.match(text or "")
    return " ".join(match.group(1).lower().split()) if match else None


def anchored_schedule(plan, speed):
    raw = np.cumsum(np.linalg.norm(np.diff(np.vstack((np.zeros(2), plan[:, :2])), axis=0), axis=1))
    length = raw[-1]
    u = np.arange(1, len(raw) + 1, dtype=float) / len(raw)
    b1 = 3 * u * (1 - u) ** 2
    b2 = 3 * u ** 2 * (1 - u)
    first = np.clip(min(len(raw) * .5 * speed / 3, length), 0, length)
    base = first * b1 + length * u ** 3
    second = np.clip((raw - base) @ b2 / (b2 @ b2), first, length)
    anchor = base + second * b2
    return raw, anchor


def flags_by_speed(metadata, split):
    strata = defaultdict(list)
    for token, row in metadata.items():
        index = int(np.searchsorted(SPEED_BIN_EDGES, row["ego_speed"], side="right"))
        strata[index].append(token)
    selected = set()
    coverage = {}
    for index, tokens in sorted(strata.items()):
        count = sum(metadata[token]["match"] is not None for token in tokens)
        tokens.sort(key=lambda token: hashlib.sha256(f"{SHUFFLE_SALT}:{split}:{token}".encode()).digest())
        selected.update(tokens[:count])
        coverage[str(index)] = {"scenes": len(tokens), "text_count": count, "shuffled_count": count}
    return selected, coverage


def bank(a, b, twist, matched, shuffled):
    speed = float(np.linalg.norm(twist[:2]))
    raw, anchor = anchored_schedule(b, speed)
    conservative = np.minimum(anchor, raw)
    if (not np.all(np.diff(conservative) >= -1e-10) or anchor[-1] != raw[-1] or
            conservative[-1] != raw[-1] or not np.all(conservative <= raw)):
        raise ValueError("The cap must be monotone, endpoint preserving and bounded by raw progress")
    native_anchor = clock_bank(a, b, twist)["anchored"]
    if not np.array_equal(retimed(b, anchor), native_anchor):
        raise ValueError("Analytic clock differs from the frozen anchored policy")
    capped = retimed(b, conservative)
    use_kinematics = bool(raw[-1] / 4 < speed)
    routes = {"aa": a, "bb": b, "anchored": native_anchor, "all_cap": capped,
              "text_gate": capped if matched else native_anchor,
              "kinematic_gate": capped if use_kinematics else native_anchor,
              "shuffled_text": capped if shuffled else native_anchor}
    provenance = {"raw_cumulative_m": raw.tolist(), "anchored_cumulative_m": anchor.tolist(),
                  "capped_cumulative_m": conservative.tolist(), "reductions_m": (anchor - conservative).tolist(),
                  "current_speed_m_s": speed, "raw_mean_speed_m_s": float(raw[-1] / 4),
                  "text_gate": bool(matched), "kinematic_gate": use_kinematics, "shuffled_text": bool(shuffled),
                  "cap_changes_schedule": bool(np.any(anchor - conservative > 1e-9))}
    return routes, provenance
