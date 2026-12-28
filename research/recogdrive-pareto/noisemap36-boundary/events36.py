"""R36 offline event selection and two-trajectory diagnostics. Only NumPy required.

Use one scene, request, world frame and independent pilot per call. Boxes are
(center x, center y, yaw radians, full length, full width) in metres, after
tracking, on the 40 future ticks 0.1,...,4.0 s. Drop the simulator's t=0.
Actors map stable string IDs to [40,5] tracks, NaNs marking absent samples.
A fault log lists (actor_id, zero-based future tick) from the original scorer.
An empty log means observed clear. None means unavailable.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np

T = 40
EPS_M = 1e-9


def _valid(box):
    return np.isfinite(box).all(-1) & (box[..., 3:] > 0).all(-1)


def _axes(box):
    c, s = np.cos(box[..., 2]), np.sin(box[..., 2])
    return np.stack((np.stack((c, s), -1), np.stack((-s, c), -1)), -2)


def sat_margin(ego, actor):
    """Broadcast [...,5] boxes to signed SAT clearance [...] and normal [...,2].

    The largest separating-axis gap is positive outside, negative inside and
    zero at contact (1 nm tolerance). This is a projected gap, not Euclidean
    corner distance. Moving ego along the active unit normal increases the gap.
    Axis ties prefer ego length, ego width, actor length, then actor width.
    Invalid boxes return NaNs in both outputs.
    """
    e, a = np.asarray(ego, float), np.asarray(actor, float)
    if e.shape[-1:] != (5,) or a.shape[-1:] != (5,):
        raise ValueError("expected [...,5] rectangles")
    e, a = np.broadcast_arrays(e, a)
    valid = _valid(e) & _valid(a)
    e, a = (np.where(valid[..., None], b, 0.) for b in (e, a))
    u, v = _axes(e), _axes(a)
    axes = np.concatenate((u, v), axis=-2)
    projection = np.einsum("...ij,...j->...i", axes, e[..., :2] - a[..., :2])
    gap = np.abs(projection)
    for basis, box in ((u, e), (v, a)):
        cosines = np.einsum("...ik,...jk->...ij", axes, basis)
        gap -= .5 * np.einsum("...ij,...j->...i", np.abs(cosines), box[..., 3:])
    oriented = np.where(projection[..., None] < 0, -axes, axes)
    active = gap.argmax(-1)[..., None, None]
    normal = np.take_along_axis(oriented, active, -2)[..., 0, :]
    margin = gap.max(-1)
    margin = np.where(np.abs(margin) <= EPS_M, 0., margin)
    return np.where(valid, margin, np.nan), np.where(valid[..., None], normal, np.nan)


@dataclass(frozen=True)
class Event:
    actor_id: str
    index: int
    margin: float
    normal: tuple
    pilot_fault: Optional[bool]

    @property
    def start(self):
        return max(0, self.index - 2)

    @property
    def stop(self):
        return min(T, self.index + 3)

    @property
    def pre_stop(self):
        return max(0, self.index - 9)  # through t* - 1.0 s inclusive


def _log(faults):
    if faults is None:
        return None
    rows = list(faults)
    if any(not isinstance(i, (int, np.integer)) or not 0 <= i < T for _, i in rows):
        raise ValueError("fault ticks must index the future grid 0..39")
    return sorted(rows, key=lambda row: (row[1], row[0]))


def select_event(pilot, actors, faults=None):
    """Freeze one event from a [40,5] pilot before either pair member is drawn.

    Prefer the first recorded at-fault contact. Otherwise use first geometric
    contact or the smallest positive SAT gap, ties by time then ID. Reject
    unusable primary conflicts instead of moving to an unrelated later one.
    """
    pilot = np.asarray(pilot, float)
    if pilot.shape != (T, 5) or not _valid(pilot).all():
        raise ValueError("need a complete tracked pilot [40,5]")
    log = _log(faults)
    if not actors:
        return None
    ids = sorted(actors)
    boxes = np.stack([actors[k] for k in ids])
    if boxes.shape != (len(ids), T, 5):
        raise ValueError("actor tracks must be [40,5]")
    m, n = sat_margin(pilot, boxes)
    if log:
        name, i = log[0]
        if name not in actors:
            return None
        j = ids.index(name)
    else:
        # Row-major order on [time, actor] resolves ties deterministically.
        candidates = np.where(np.isfinite(m), np.maximum(m, 0.), np.inf).T
        i, j = np.unravel_index(candidates.argmin(), candidates.shape)
    if not -.5 - EPS_M <= m[j, i] <= 1. + EPS_M or i < 10:
        return None
    return Event(ids[j], int(i), float(m[j, i]), tuple(map(float, n[j, i])),
                 None if log is None else bool(log))


BANDS = (5, 10, 20)
METRIC_KEYS = (
    "event_known", "fault_known", "event_fault_known", "speed_known",
    "score0", "score1", "pass0", "pass1",
    "nc_flip", "ttc_only", "dac_flip", "progress_delta", "fault_nc_disagree",
    "first_fault0_s", "first_fault1_s", "time_s", "pre_max_m", "window_max_m",
    "pre_yaw_rad", "window_yaw_rad", "pre_speed_mps", "window_speed_mps",
    "post_known", "post_max_m", "at_m", "projected_delta_m", "normal_cos_min",
    "margin0_m", "margin1_m", "margin_delta_m", "geo_flip", "close",
    "target0", "target1", "target_flip", "target_gap", "other_fault", "early_target", "late_target",
) + tuple(f"{name}{cm:02}" for cm in BANDS for name in
          ("near", "geo", "local", "effective", "strict")) + tuple(
              f"geo{cm:02}_same_target" for cm in BANDS)


def pair_metrics(event, actors, ego, scores, faults=None, *, speed=None):
    """Flat scalar metrics for a predetermined pair in original sample order.

    ego [2,40,5], optional tracked speed [2,40] m/s, scores [2,>=7] in R32
    order S,NC,DAC,progress,TTC,comfort,direction on [0,1]. faults is a pair
    of logs. Deltas are 1 minus 0, except target_gap (clear minus at-fault
    side). Zero first-fault time means no fault on the observed future grid.

    Keep every row. If event=None, either log missing, speed missing or post
    empty, corresponding unavailable fields are zero placeholders. Use the
    *_known masks for conditional denominators. For each band (suffix in cm)
    near uses both fixed-time gaps, geo adds strict sign reversal and close,
    local uses near + close + target fault XOR, effective adds the clear-side
    five gates, S>=.90 and directed gap>=.10. strict also requires that the
    fault side penetrates and the clear side separates at exactly t*.
    Target flags use the first at-fault tick for the chosen actor on each
    trajectory. early_target/late_target indicate either side outside W.
    geoXX_same_target counts geoXX with known, equal target fault flags.
    """
    ego = np.asarray(ego, float)
    score_dtype = np.asarray(scores).dtype
    scores = np.asarray(scores, float)
    if ego.shape != (2, T, 5) or not _valid(ego).all():
        raise ValueError("need complete tracked ego boxes [2,40,5]")
    if scores.ndim != 2 or scores.shape[0] != 2 or scores.shape[1] < 7:
        raise ValueError("scores must be [2,>=7]")
    if not np.isfinite(scores[:, :7]).all() or np.any((scores[:, :7] < -1e-7) | (scores[:, :7] > 1 + 1e-7)):
        raise ValueError("need finite normalized scores")
    if speed is not None:
        speed = np.asarray(speed, float)
        if speed.shape != (2, T) or not np.isfinite(speed).all():
            raise ValueError("speed must be finite [2,40]")
    f0, f1 = (None, None) if faults is None else faults
    logs = (_log(f0), _log(f1))
    known = None not in logs
    gates = scores[:, [1, 2, 4, 5, 6]] >= .999999
    passed = gates.all(1)
    changed = gates[0] != gates[1]
    out = dict.fromkeys(METRIC_KEYS, 0)
    out.update(event_known=int(event is not None), fault_known=int(known),
               event_fault_known=int(event is not None and known),
               speed_known=int(speed is not None), score0=float(scores[0, 0]),
               score1=float(scores[1, 0]), pass0=int(passed[0]), pass1=int(passed[1]),
               nc_flip=int(changed[0]), ttc_only=int(changed[2] and changed.sum() == 1),
               dac_flip=int(changed[1]), progress_delta=float(scores[1, 3] - scores[0, 3]))
    if known:
        for k, log in enumerate(logs):
            if log:
                out[f"first_fault{k}_s"] = (int(log[0][1]) + 1) / 10.
        out["fault_nc_disagree"] = int(any(bool(log) == gates[k, 0] for k, log in enumerate(logs)))
    if event is None:
        return out

    i = event.index
    if not 10 <= i < T:
        raise ValueError("no full pre-event measurement")
    a = np.asarray(actors[event.actor_id], float)
    if a.shape != (T, 5) or not _valid(a[i]):
        raise ValueError("target actor missing at frozen event")
    m, normal = sat_margin(ego[:, i], a[i])
    delta = ego[1] - ego[0]
    dist = np.linalg.norm(delta[:, :2], axis=-1)
    yaw = np.abs(np.arctan2(np.sin(delta[:, 2]), np.cos(delta[:, 2])))
    for label, region in (("pre", slice(0, event.pre_stop)),
                          ("window", slice(event.start, event.stop))):
        out[label + "_max_m"] = float(dist[region].max())
        out[label + "_yaw_rad"] = float(yaw[region].max())
        if speed is not None:
            out[label + "_speed_mps"] = float(np.abs(speed[1, region] - speed[0, region]).max())
    if event.stop < T:
        out.update(post_known=1, post_max_m=float(dist[event.stop:].max()))
    close = max(out["pre_max_m"], out["window_max_m"]) <= .5 + EPS_M
    geo = m.min() < 0 < m.max()
    out.update(time_s=(i + 1) / 10., at_m=float(dist[i]),
               projected_delta_m=float(delta[i, :2] @ event.normal),
               normal_cos_min=float((normal @ event.normal).min()),
               margin0_m=float(m[0]), margin1_m=float(m[1]), margin_delta_m=float(m[1] - m[0]),
               geo_flip=int(geo), close=int(close))

    flip = qualified = aligned = False
    if known:
        first = [next((t for j, t in log if j == event.actor_id), None) for log in logs]
        hit = [t is not None and event.start <= t < event.stop for t in first]
        flip = hit[0] != hit[1]
        out.update(target0=int(hit[0]), target1=int(hit[1]), target_flip=int(flip),
                   other_fault=int(any(j != event.actor_id for log in logs for j, _ in log)),
                   early_target=int(any(t is not None and t < event.start for t in first)),
                   late_target=int(any(t is not None and t >= event.stop for t in first)))
        if flip:
            good = int(hit[0])
            bad = 1 - good
            gap = float(scores[good, 0] - scores[bad, 0])
            out["target_gap"] = gap
            # Compare at storage precision. Allow one ULP for subtraction.
            dtype = np.float32 if score_dtype == np.float32 else np.float64
            qualified = (passed[good] and scores[good, 0] >= dtype(.90)
                         and gap >= .10 - np.finfo(dtype).eps)
            aligned = m[bad] < 0 < m[good]
    for cm in BANDS:
        near = np.abs(m).max() <= cm / 100. + EPS_M
        local = near and close and flip
        out[f"near{cm:02}"] = int(near)
        out[f"geo{cm:02}"] = int(near and close and geo)
        out[f"geo{cm:02}_same_target"] = int(near and close and geo and known and not flip)
        out[f"local{cm:02}"] = int(local)
        out[f"effective{cm:02}"] = int(local and qualified)
        out[f"strict{cm:02}"] = int(local and qualified and aligned)
    return out
