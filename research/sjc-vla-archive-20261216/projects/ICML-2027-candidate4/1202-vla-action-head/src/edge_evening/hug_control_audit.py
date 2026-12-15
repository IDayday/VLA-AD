"""Audit initial equality, executed motion and official failure events across HUGSIM policies."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from hug_pairs import RECENT, METRICS, read, sha, write


CTRL = "corrected_heading_v1"
NOMINEE = "local-nominee"
HARD = "local-hard-behavior"
OTHER = ("local-same-epsilon-ungated", "winner", "world-point-v2", "compact-nominee", "native-soft-mix")
ROOT = RECENT.parent / "hug-control-diagnostic"


def first_true(mask):
    ix = np.flatnonzero(mask)
    return int(ix[0]) if len(ix) else None


def position_delta(a, b):
    d = a - b
    heading = np.abs(np.arctan2(np.sin(d[..., 2]), np.cos(d[..., 2])))
    return np.linalg.norm(d[..., :2], axis=-1), heading


def episode(folder):
    accepted = read(folder / "accepted.json")
    p = folder / "COMPLETE.json"
    official = read(p)
    m, t = folder / "OFFICIAL_METRICS.json", folder / "EDGE_TRACE.json"
    if (sha(p) != accepted["official_receipt_sha256"] or sha(m) != official["official_metrics_sha256"]
            or sha(t) != accepted["trace_sha256"] or official["scenario_id"] != accepted["scenario_id"]
            or official["controller"] != CTRL or official["status"] != "complete"):
        raise ValueError(f"Inconsistent native HUG episode {folder}")
    traces = read(t)
    steps, actions = traces["steps"], traces["applied"]
    data = read(m)
    trace_metrics = data["details"]
    poses = np.asarray([k["native_plan"] for k in steps])
    aux = np.asarray([k["aux"] for k in steps])
    applied = np.asarray([[a[k] for k in ("acc", "steer_rate")] for a in actions])
    boxes = np.asarray([a["ego_box"] for a in actions]); time = np.asarray([a["timestamp"] for a in actions])
    n = official["frames"]
    if len(time) != n or aux.shape != (n, 24) or poses.shape != (n, 8, 3) or boxes.shape != (n, 7):
        raise ValueError(f"Changed per-step native control trace {folder}")
    if np.any(np.abs(np.diff(time) - .25) > .000001):
        raise ValueError(f"Native 4 Hz control clock changed at {folder}")
    if not np.isfinite(poses).all() or not np.isfinite(aux).all():
        raise ValueError(f"Nonfinite proposal or present input at {folder}")
    details = sorted(((float(ts), row) for ts, row in trace_metrics.items()), key=lambda x: x[0])
    if len(details) != n or not np.allclose([x[0] for x in details], time, rtol=0, atol=1e-6):
        raise ValueError(f"Native episode detail timestamps changed at {folder}")
    nc = np.asarray([d["nc"] for _, d in details]); dac = np.asarray([d["dac"] for _, d in details])
    speed = aux[:, 16]
    # At step k>=1 the anchor pose is the post-action pose at k-1. The first waypoint is at +0.5s.
    heading = boxes[:-2, -1]; xy = poses[1:-1, 0, :2]
    forward, left = xy.T
    c, s = np.cos(heading), np.sin(heading)
    target = boxes[:-2, :2] + np.column_stack((c*forward-s*left, s*forward+c*left))
    tracking = np.linalg.norm(boxes[2:, :2] - target, axis=1)
    first = hashlib.sha256(json.dumps(accepted["first"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    summaries = {k: float(official["raw_official_scores"][k]) for k in METRICS}
    summaries.update({"completed_90p": float(official["terminal"]["route_completion"] >= .9),
                      "terminal_collision": float(official["terminal"]["collision"]), "native_collision_steps": float((nc < 1).mean()),
                      "native_offroad_steps": float((dac < 1).mean()), "stopped_steps": float((abs(speed) < .5).mean()),
                      "backward_ego_steps": float((speed < -.1).mean()), "rearward_command_steps": float((poses[:, 0, 0] < -.02).mean()),
                      "tracking_error_m": float(tracking.mean()) if len(tracking) else None, "terminal_speed_mps": float(speed[-1]),
                      "decision_count": n, "timed_tracking_pairs": len(tracking)})
    return {"identity": (official["scenario_id"], official["dataset"], official["reconstruction"], official["mode"],
                         official["yaml_sha256"], official["simulator_seed"], official["session_seed"], first),
            "summary": summaries, "plans": poses, "controls": applied, "box": boxes, "time": time,
            "first_nc_failure": first_true(nc < 1), "first_dac_failure": first_true(dac < 1),
            "native": sha(p), "trace": sha(t)}


def compare_episode(original, control):
    if original["identity"] != control["identity"]:
        raise ValueError("The two rollouts did not start on the same native scenario and observation")
    n = min(len(original["plans"]), len(control["plans"]))
    xy, yaw = position_delta(original["plans"][:n], control["plans"][:n])
    action = first_true(np.abs(original["controls"][:n] - control["controls"][:n]).max(axis=1) > 0)
    diff = np.abs(original["controls"][:n] - control["controls"][:n])
    meaningful = first_true((diff[:, 0] > .10) | (diff[:, 1] > .02))
    planned = first_true((xy.max(1) > .10) | (yaw.max(1) > .025))
    pivot = int(planned) if planned is not None else None
    before = (pivot is not None and np.array_equal(original["controls"][:pivot], control["controls"][:pivot])
              and np.array_equal(original["box"][:pivot], control["box"][:pivot]))
    name, data, recon, mode = original["identity"][:4]
    return {"scenario": name, "dataset": data, "reconstruction": recon, "mode": mode,
            "first_meaningful_plan_step": planned, "first_meaningful_control_step": meaningful, "first_exact_control_difference": action,
            "initial_plan_max_m": float(xy[0].max()), "initial_plan_max_yaw_rad": float(yaw[0].max()),
            "observed_controls_and_ego_before_plan_difference_equal": bool(before),
            "plan_difference_m": float(xy[pivot].max()) if pivot is not None else None,
            "plan_difference_yaw": float(yaw[pivot].max()) if pivot is not None else None,
            "nominee": original["summary"], "control": control["summary"],
            "failure_steps": {"nominee_nc": original["first_nc_failure"], "control_nc": control["first_nc_failure"],
                              "nominee_dac": original["first_dac_failure"], "control_dac": control["first_dac_failure"]},
            "native_receipts": [original["native"], control["native"]], "trace_receipts": [original["trace"], control["trace"]]}


def summarize(rows):
    metrics = [k for k in rows[0]["nominee"] if k != "timed_tracking_pairs"]
    results = {}
    for name in metrics:
        used = [r for r in rows if r["nominee"][name] is not None and r["control"][name] is not None]
        if not used:
            continue
        v = np.asarray([[r["nominee"][name], r["control"][name]] for r in used])
        recs, ix, cnt = np.unique([r["reconstruction"] for r in used], return_inverse=True, return_counts=True)
        draws = np.random.default_rng(271246).multinomial(len(recs), np.full(len(recs), 1/len(recs)), size=10000)
        d = v[:, 0] - v[:, 1]
        ci = np.quantile(draws @ np.bincount(ix, weights=d) / (draws @ cnt), [.025, .975]).tolist()
        results[name] = {"means": v.mean(0).tolist(), "difference": float(d.mean()), "ci95": ci,
                         "episodes": len(used), "reconstructions": len(recs)}
    return results


def first_layer(control, smoke=False):
    cases = {}
    for arm in (NOMINEE, control):
        home = RECENT / CTRL / arm / "full"
        p = home / "complete.json"
        proof = read(p)
        leaves = sorted((home / "episodes" / arm).glob("*/*/accepted.json"))
        if not (proof["scenes"], proof["reconstructions"], len(leaves)) == (436, 81, 436):
            raise ValueError("Need complete native HUGSIM before comparing failures")
        cases[arm] = ({str(x.parent.relative_to(home / "episodes" / arm)): x.parent for x in leaves}, sha(p))
    a, p = cases[NOMINEE]; b, q = cases[control]
    if a.keys() != b.keys():
        raise ValueError("The two accepted episode rosters differ")
    roster = sorted(a)[:2] if smoke else sorted(a)
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(lambda case: compare_episode(episode(a[case]), episode(b[case])), roster))
    stats = summarize(rows)
    if len(rows) == 436 and stats["hdscore"]["reconstructions"] != 81:
        raise ValueError("Unexpected reconstruction distribution")
    strata = {}
    for row in rows:
        strata.setdefault((row["dataset"], row["mode"]), []).append(row)
    out = {"status": "ENGINEERING" if smoke else "OBSERVATIONAL_NATIVE_HUGSIM_PAIRING", "controller": CTRL,
           "paired_control": control, "native": [p, q], "episodes": len(rows), "identical_initial_observation": len(rows),
           "bootstrap_reconstructions": 10000, "metrics": stats, "scenario_rows": rows,
           "by_difficulty_and_source": {"/".join(k): summarize(v) for k, v in strata.items()}}
    write(ROOT / (("engineering-" if smoke else "paired-") + control + ".json"), out)
    print(control, len(rows), stats["hdscore"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", choices=(HARD, *OTHER))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    first_layer(args.control, args.smoke)
