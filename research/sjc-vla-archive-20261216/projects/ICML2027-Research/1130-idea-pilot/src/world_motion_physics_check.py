"""Rebuild frozen motion twins with upstream HUGSIM integration and polygon collisions."""

import argparse
import ast
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import pickle
from types import SimpleNamespace
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as SCR
import yaml

from feedback_data import save_json

TASK = Path(__file__).resolve().parents[1]
INPUT = TASK / "inputs/world-motion"
BANK = TASK / "inputs/world-pairs"
RESULT = TASK / "results/world-motion"
SOURCE = Path("/mnt/workspace/ReCogDrive/1104-hugsim_core_workflow_evaluation/vendor/"
              "HUGSIM-62c690d39fd90020e68a196bd8bcc1c4d4191f2e")
DEPS = Path("/mnt/workspace/Alpamayo/1121-first-baselines/work/hugsim/runtime/deps")
ENV = SOURCE / "sim/hugsim_env/envs/hug_sim.py"
SCORE = SOURCE / "sim/utils/score_calculator.py"
UTILS = SOURCE / "sim/utils/sim_utils.py"
KINEMATIC = SOURCE / "configs/sim/kinematic.yaml"
DT = 0.25
SPEED_ORDER = ("slow", "fast")
HORIZONS = (4, 6)
SUBSTEPS = 20


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_shapely():
    try:
        import shapely
    except ModuleNotFoundError:
        sys.path.append(str(DEPS))
        import shapely
    return shapely


def node(path, name):
    root = ast.parse(path.read_text())
    selected, = [n for n in root.body if getattr(n, "name", None) == name]
    return selected


def isolated(definition, path, scope):
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), scope)
    return scope[definition.name]


@lru_cache(maxsize=1)
def upstream():
    geometry = load_shapely()
    rectangle = isolated(node(SCORE, "create_rectangle"), SCORE,
                         {"np": np, "ShapelyPolygon": geometry.Polygon})
    foreground = isolated(node(ENV, "fg_collision_det"), ENV, {"create_rectangle": rectangle})
    env_class = node(ENV, "HUGSimEnv")
    native_step, = [n for n in env_class.body if getattr(n, "name", None) == "step"]
    lines = [ast.unparse(n) for n in native_step.body]
    first, last = lines.index("steer_rate, acc = (action['steer_rate'], action['acc'])"), next(
        i for i, line in enumerate(lines) if line.startswith("terminated ="))
    native_step.body = native_step.body[first:last]
    transition = isolated(native_step, ENV, {"np": np})
    dense = isolated(node(UTILS, "dense_cam_poses"), UTILS, {"np": np, "SCR": SCR})
    cfg = yaml.safe_load(KINEMATIC.read_text())
    if cfg["dt"] != DT:
        raise ValueError("Unexpected frozen HUGSIM clock")
    return SimpleNamespace(shapely=geometry, rectangle=rectangle, foreground=foreground,
                           transition=transition, dense=dense, kinematic=cfg)


def array_box(row):
    x, y, yaw, _, _ = row
    return [x, y, 0.0, 1.6, 3.0, 1.5, yaw]


def steer_from_heading(previous, current):
    yaw_change = current["ego_box"][6] - previous["ego_box"][6]
    yaw_change = np.arctan2(np.sin(yaw_change), np.cos(yaw_change))
    cfg = upstream().kinematic
    return float(np.arctan(-(cfg["Lf"] + cfg["Lr"]) * yaw_change / (DT * current["ego_velo"])))


def initial_ego(case):
    earlier, now = case["ego_states_prefix"][-2:]
    x, y, _, _, _, _, yaw = now["ego_box"]
    return np.array([x, y, yaw, now["ego_velo"], steer_from_heading(earlier, now)])


def advance(ego, action):
    x, y, yaw, speed, steer = ego
    state = SimpleNamespace(vab=np.array([-y, x]), vr=np.array([0., -yaw, 0.]),
                            velo=speed, steer=steer, dt=DT, kinematic=upstream().kinematic)
    upstream().transition(state, {"acc": action[0], "steer_rate": action[1]})
    return np.array([state.vab[1], -state.vab[0], -state.vr[1], state.velo, state.steer])


def source_controls(speed, steps):
    # Reconstruct the frozen menu directly from its definition, without invoking its Python module.
    targets = (max(speed, 5.0), 0.45 * speed)
    result = []
    for target in targets:
        values = np.zeros((steps, 2))
        v = speed
        for k in range(steps):
            v_new = min(target, v + DT) if target >= v else max(target, v - 2 * DT)
            values[k, 0] = (v_new - v) / DT
            v = v_new
        result.append(values)
    return result


def integrate(initial, controls):
    poses = [initial]
    for row in controls:
        poses.append(advance(poses[-1], row))
    return np.asarray(poses)


def actor_boxes(case, dimensions, times):
    anchor = case["actor_anchor"]
    xy = np.asarray(anchor["xy_m"])
    yaw = anchor["yaw_rad"]
    axes = np.array([np.cos(yaw), np.sin(yaw)])
    velocity = case["speed_m_s"]
    profiles = []
    for label, other in (("slow", "fast"), ("fast", "slow")):
        v = velocity[label]
        travel = v * times
        if case.get("history_profile", "constant") == "equal_endpoints":
            onset, end = velocity[other], v
            T = 1.5
            before = times <= -T
            between = (-T < times) & (times < 0)
            travel[before] = -T * (onset + end) / 2 + onset * (times[before] + T)
            t = times[between] + T
            travel[between] = -T * (onset + end) / 2 + onset * t + (end - onset) * t**2 / (2 * T)
        row = np.zeros((len(times), 7))
        row[:, :2] = xy + travel[:, None] * axes
        row[:, 3:6] = dimensions
        row[:, 6] = yaw
        profiles.append(row)
    return np.asarray(profiles)


def polygon(box):
    x, y, _, w, length, _, yaw = box
    return upstream().rectangle(x, y, w, length, yaw)


def signed_edge_gap(a, b):
    """Independent separating-axis margin calculated from upstream rectangle vertices."""
    p = np.asarray(a.exterior.coords[:-1])
    q = np.asarray(b.exterior.coords[:-1])
    edges = np.concatenate((p[1:3] - p[:2], q[1:3] - q[:2]), axis=0)
    normals = edges[:, [1, 0]] * [1., -1.]
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    ap = p @ normals.T
    bp = q @ normals.T
    return float(np.maximum(bp.min(axis=0) - ap.max(axis=0), ap.min(axis=0) - bp.max(axis=0)).max())


def evaluate_tracks(ego, worlds):
    """Check arrays ego(T,5) and actors(W,T,A,7) on the same native 4 Hz clock.

    Global ego axes are x-forward, y-left and ccw yaw, with speed and right-positive steer.
    Actor boxes are x-forward, y-left, z-up, width, length, height and ccw yaw.
    Use A=0 for an empty world. Return upstream contact and independent signed margin per step.
    """
    ego = np.asarray(ego, dtype=np.float64)
    if ego.ndim != 2 or ego.shape[1] != 5 or not np.isfinite(ego).all():
        raise ValueError("Ego states must be finite (T,5) arrays")
    worlds = list(worlds)
    boxes = [array_box(row) for row in ego]
    contacts = np.zeros((len(worlds), len(ego)), dtype=bool)
    gaps = np.full(contacts.shape, np.inf)
    for w, world in enumerate(worlds):
        actor = np.asarray(world, dtype=np.float64)
        if actor.ndim == 2 and actor.shape[-1] == 7:
            actor = actor[:, None, :]
        if (actor.ndim != 3 or actor.shape[0] != len(ego) or actor.shape[-1] != 7
                or not np.isfinite(actor).all() or np.any(actor[..., 3:6] <= 0)):
            raise ValueError("Each world requires finite (T,A,7) boxes with positive dimensions")
        for t, (e, others) in enumerate(zip(boxes, actor, strict=True)):
            contacts[w, t] = upstream().foreground(e, others)
            ego_poly = polygon(e)
            gaps[w, t] = min((signed_edge_gap(ego_poly, polygon(o)) for o in others), default=np.inf)
    return contacts, gaps


def evaluate_controls(ego, controls, worlds):
    """Integrate a shared control sequence once and return both worlds' physical endpoints."""
    poses = integrate(np.asarray(ego, dtype=np.float64), controls)
    hits, margins = evaluate_tracks(poses, worlds)
    total = np.r_[0., np.cumsum(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1))]
    first = [first_true(row) for row in hits]
    return {"time_s": np.arange(len(poses)) * DT, "ego": poses, "contact": hits,
            "signed_clearance_m": margins, "path_length_m": total,
            "first_contact_step": first,
            "path_to_first_contact_or_horizon_m": [float(total[i if i >= 0 else -1]) for i in first]}


def fine_polygons(x, y, yaw, width, length):
    # Equivalent batched shape for the interpolation sensitivity check.
    c, s = np.cos(yaw), np.sin(yaw)
    longitudinal = np.asarray(length)[..., None] / 2 * np.array([1, 1, -1, -1])
    lateral = np.asarray(width)[..., None] / 2 * np.array([1, -1, -1, 1])
    return upstream().shapely.polygons(np.stack((
        x[:, None] + c[:, None] * longitudinal - s[:, None] * lateral,
        y[:, None] + s[:, None] * longitudinal + c[:, None] * lateral,
    ), axis=-1))


def swept(case, dimensions, tracks):
    period = len(tracks[0]) - 1
    native_t = DT * np.arange(period + 1)
    dense_t = (DT / SUBSTEPS) * np.arange(SUBSTEPS * period + 1)
    actors = actor_boxes(case, dimensions, dense_t)
    ego_polys = []
    for track in tracks:
        x = np.interp(dense_t, native_t, track[:, 0])
        y = np.interp(dense_t, native_t, track[:, 1])
        yaw = np.interp(dense_t, native_t, np.unwrap(track[:, 2]))
        ego_polys.append(fine_polygons(x, y, yaw, 1.6, 3.0))
    contacts = []
    for actor in actors:
        actor_poly = fine_polygons(actor[:, 0], actor[:, 1], actor[:, 6], actor[:, 3], actor[:, 4])
        contacts.append([upstream().shapely.intersects(e, actor_poly) for e in ego_polys])
    return dense_t, np.asarray(contacts)


def horizon_result(tracks, hits, gaps, horizon):
    last = round(horizon / DT)
    path = np.asarray([np.linalg.norm(np.diff(a[:last + 1, :2], axis=0), axis=1).sum() for a in tracks])
    hit = hits[:, :, :last + 1]
    first = [[int(np.flatnonzero(r)[0]) if r.any() else -1 for r in world] for world in hit]
    contact = hit.any(axis=-1)
    score = 100 * (~contact) * path[None, :] / max(path.max(), 1e-8)
    return {"contact": contact.tolist(), "first_contact_step": first,
            "clearance_m": gaps[:, :, :last + 1].min(axis=-1).tolist(),
            "path_metres": path.tolist(), "score": score.tolist(), "best_fixed": int(score.mean(0).argmax()),
            "best_by_world": score.argmax(1).tolist(),
            "information_value_pp": float(score.max(1).mean() - score.mean(0).max())}


@lru_cache(maxsize=4)
def road(path):
    with Path(path).open("rb") as f:
        poses, height, commands = pickle.load(f)
    poses, _ = upstream().dense(poses, commands)
    return poses, height


def route_flags(world, tracks):
    poses, _ = road(world["ground_parameters"])
    route = poses[:, (2, 0), 3] * [1, -1]
    # The native route compares every camera center in preferred index order.
    per = []
    for track in tracks:
        dist = np.linalg.norm(track[:, None, :2] - route[None, :, :], axis=-1)
        idx = dist.argmin(axis=1)
        m = dist[np.arange(len(idx)), idx]
        completed = (idx + 1) / (len(route) * 0.9)
        per.append({"max_offset_m": float(m.max()), "first_over_10m_step": first_true(m > 10),
                    "first_native_completion_step": first_true(completed >= 1)})
    return per


def first_true(values):
    ids = np.flatnonzero(values)
    return int(ids[0]) if len(ids) else -1


@lru_cache(maxsize=2)
def static_checkpoint(path):
    import torch

    torch.set_num_threads(1)
    raw, _ = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    relevant = np.flatnonzero(raw[7].detach().numpy()[:, 0] > np.log(4))
    cls = raw[4].detach().numpy()[relevant].argmax(axis=1)
    xyz = raw[1].detach().numpy()[relevant[(cls > 1) & (cls != 10)]]
    return xyz, cKDTree(xyz)


def background_steps(world, track):
    """Apply the native >100 points inside ego-volume check with native opacity classes."""
    points, tree = static_checkpoint(world["scene_model"])
    route, _ = road(world["ground_parameters"])
    vr = np.radians(world["yaml"]["start_euler"])
    result = []
    for x, y, yaw, _, _ in track:
        camera = route[np.argmin(np.square(route[:, 0, 3] + y) + np.square(route[:, 2, 3] - x))]
        body = np.array([-y, 0., x])
        # Orthogonal projection onto the reference plane gives the native y coordinate.
        q = camera[:3, :3].T @ (body - camera[:3, 3])
        q[1] = 0.
        body[1] = (camera[:3, :3] @ q + camera[:3, 3])[1]
        local_frame = SCR.from_euler("XYZ", [vr[0], -yaw, vr[2]]).as_matrix()
        local = (points[tree.query_ball_point(body, 2.5)] - body) @ local_frame
        inside = ((np.abs(local[:, 0]) < .8) & (np.abs(local[:, 2]) < 1.5)
                  & (local[:, 1] > 0) & (local[:, 1] < 1.5))
        result.append(int(inside.sum()))
    return {"max_inside_points": max(result), "first_background_contact_step": first_true(np.asarray(result) > 100)}


def check_native_prefix(case):
    """Compare x/y and speed to the archived prefix using logged acceleration."""
    states = case["ego_states_prefix"]
    maxima = np.zeros(3)
    validated = 0
    for i, (prev, now) in enumerate(zip(states[:-1], states[1:], strict=True), 1):
        if now["timestamp"] != i * DT or prev["timestamp"] != (i - 1) * DT:
            raise ValueError("Archived prefix violates nominal HUGSIM clock")
        if abs(now["ego_velo"]) < .15 or abs(prev["ego_velo"]) < .15:
            continue
        steer_prev = steer_from_heading(states[i - 2], prev) if i > 1 else 0
        steer_now = steer_from_heading(prev, now)
        x, y, _, _, _, _, yaw = prev["ego_box"]
        expected = np.array([*now["ego_box"][:2], now["ego_velo"]])
        predicted = advance([x, y, yaw, prev["ego_velo"], steer_prev],
                            [now["accelerate"], (steer_now - steer_prev) / DT])
        maxima = np.maximum(maxima, np.abs(predicted[[0, 1, 3]] - expected))
        validated += 1
    return {"steps": validated, "xy_velocity_max_abs_delta": maxima.tolist()}


def verify(manifest, endpoints, menu, output, background_per_dataset):
    cases = read(manifest)["cases"]
    endpoint = read(endpoints)["cases"]
    labels = {a["id"]: a for a in read(menu)["rows"]}
    worlds = read(BANK / "worlds.json")
    pairs = {p["pair_id"]: p for p in read(BANK / "pairs.json")}
    originals = {c["id"]: c for c in cases}
    if len(cases) != len(originals) or set(originals) != set(labels):
        raise ValueError("Frozen manifest and physical menu do not align")
    route_groups = defaultdict(set)
    for case in cases:
        route_groups[case["group"].split("/")[0]].add(case["group"])
    sample = {g for groups in route_groups.values()
              for g in sorted(groups, key=lambda s: hashlib.sha256(s.encode()).digest())[:background_per_dataset]}
    summary = {h: {"cells": 0, "contact_mismatch": 0, "first_step_mismatch": 0, "choice_mismatch": 0,
                   "score_max_abs_delta": 0., "clearance_max_abs_delta_m": 0., "path_max_abs_delta_m": 0.,
                   "swept_only_contacts": 0, "swept_time_advance_max_s": 0.,
                   "swept_only_details": [],
                   "native_route_over_10m_actions": 0, "native_route_completion_actions": 0,
                   "background_contact_actions_sample": 0, "background_actions_sample": 0}
               for h in HORIZONS}
    per_case, cached, prefix_replay = [], {}, {}
    endpoint_errors = Counter()
    first_seen = {}
    for c in (*cases, *endpoint):
        case_id, group = c["id"], c["group"]
        pair = pairs[c["pair_id"]]
        clear, _ = (worlds[idx] for idx in pair["world_indices"])
        dims = pair["added_actor"]["wlh_m"]
        initial = initial_ego(c)
        controls = source_controls(initial[3], 24)
        tracks = [integrate(initial, controls[i]) for i in range(2)]
        actor = actor_boxes(c, dims, DT * np.arange(25))
        step = c["decision_step"]
        past = actor_boxes(c, dims, DT * (np.arange(step + 1) - step))
        exposure = c["exposure_steps"]
        if exposure != [step - 6, step - 4, step - 2, step]:
            raise ValueError(f"Exposure clock mismatch: {case_id}")
        if not np.array_equal(past[0, -1], past[1, -1]):
            raise ValueError(f"Currently different actor boxes: {case_id}")
        actual_prefix = [x["ego_box"] for x in c["ego_states_prefix"]]
        prefix_contact = any(upstream().foreground(e, [box]) for world in past
                             for e, box in zip(actual_prefix, world, strict=True))
        ancestor = c.get("parent_id")
        if ancestor is not None:
            if ancestor not in originals or not np.array_equal(past[0, exposure[0]], past[1, exposure[0]]):
                endpoint_errors["oldest_or_parent"] += 1
            if any(np.array_equal(past[0, k], past[1, k]) for k in exposure[1:3]):
                endpoint_errors["middle_frames_identical"] += 1
        first_seen[case_id] = prefix_contact
        if group not in prefix_replay:
            prefix_replay[group] = check_native_prefix(c)
        label = labels[ancestor or case_id]
        result = {"id": case_id, "parent_id": ancestor, "group": group,
                  "prefix_contact": prefix_contact, "initial_ego_max_abs_delta": float(
                      np.max(np.abs(initial - label["ego"]))), "horizons": {}}
        if ancestor is not None:
            parent_tracks, parent_actor = cached[ancestor]
            if not np.array_equal(tracks, parent_tracks) or not np.array_equal(actor, parent_actor):
                endpoint_errors["future_departs_from_parent"] += 1
        else:
            cached[case_id] = (tracks, actor)
        both = [evaluate_tracks(path, actor) for path in tracks]
        hits, gaps = (np.stack([r[k] for r in both], axis=1) for k in (0, 1))
        if not np.array_equal(hits, gaps <= 0):
            raise ValueError(f"Upstream Shapely and signed margins disagree for {case_id}")
        dense_t, dense = swept(c, dims, tracks)
        if not np.array_equal(dense[..., ::SUBSTEPS], hits):
            raise ValueError(f"Vectorized sensitivity check disagrees at native samples for {case_id}")
        route = route_flags(clear, tracks)
        background = [background_steps(clear, p) for p in tracks] if group in sample and not ancestor else None
        result["route"] = route
        result["background"] = background
        for h in HORIZONS:
            r = horizon_result(tracks, hits, gaps, h)
            bound = label[f"h{h}"]
            de = {key: float(np.max(np.abs(np.asarray(r[key]) - bound[key])))
                  for key in ("score", "clearance_m", "path_metres", "information_value_pp")}
            stats = summary[h]
            if not ancestor:
                stats["cells"] += 4
                stats["score_max_abs_delta"] = max(stats["score_max_abs_delta"], de["score"])
                stats["clearance_max_abs_delta_m"] = max(stats["clearance_max_abs_delta_m"], de["clearance_m"])
                stats["path_max_abs_delta_m"] = max(stats["path_max_abs_delta_m"], de["path_metres"])
                for key, kind in (("contact", "contact_mismatch"), ("first_contact_step", "first_step_mismatch")):
                    stats[kind] += int(np.count_nonzero(np.asarray(r[key]) != bound[key]))
                stats["choice_mismatch"] += int(r["best_fixed"] != bound["best_fixed"]
                                                or r["best_by_world"] != bound["best_by_world"])
                for x in route:
                    stats["native_route_over_10m_actions"] += 0 <= x["first_over_10m_step"] <= round(h / DT)
                    stats["native_route_completion_actions"] += 0 <= x["first_native_completion_step"] <= round(h / DT)
                if background is not None:
                    stats["background_actions_sample"] += len(background)
                    stats["background_contact_actions_sample"] += sum(
                        0 <= x["first_background_contact_step"] <= round(h / DT) for x in background)
            first_dense = [[first_true(a[dense_t <= h]) for a in world] for world in dense]
            r["first_fine_contact_s"] = [[float(dense_t[at]) if at >= 0 else None for at in world]
                                         for world in first_dense]
            if not ancestor:
                for idx, (t_native, t_fine) in enumerate(
                    zip(np.ravel(r["first_contact_step"]), np.ravel(first_dense), strict=True)
                ):
                    if t_fine >= 0:
                        if t_native < 0:
                            stats["swept_only_contacts"] += 1
                            w, a = divmod(idx, 2)
                            stats["swept_only_details"].append({
                                "id": case_id, "world": SPEED_ORDER[w], "action_index": a,
                                "fine_first_contact_s": float(dense_t[t_fine]),
                                "native_minimum_clearance_m": r["clearance_m"][w][a],
                            })
                        else:
                            stats["swept_time_advance_max_s"] = max(stats["swept_time_advance_max_s"],
                                                                  t_native * DT - dense_t[t_fine])
            result["horizons"][f"h{h}"] = {"delta": de, **r}
        per_case.append(result)
        if len(per_case) % 25 == 0:
            print(f"checked {len(per_case)}/{len(cases) + len(endpoint)} world pairs", flush=True)
    for h, stats in summary.items():
        limit = round(h / DT)
        parent_rows = [row for row in per_case if row["parent_id"] is None]
        all_group_actions = {(row["group"], a) for row in parent_rows for a in range(len(row["route"]))}
        affected_route = {(row["group"], a) for row in parent_rows for a, r in enumerate(row["route"])
                          if 0 <= r["first_over_10m_step"] <= limit}
        all_bg_actions = {(row["group"], a) for row in parent_rows for a in range(len(row["background"] or []))}
        affected_bg = {(row["group"], a) for row in parent_rows for a, r in enumerate(row["background"] or [])
                       if 0 <= r["first_background_contact_step"] <= limit}
        stats["native_route_over_10m_unique_group_actions"] = len(affected_route)
        stats["native_route_unique_group_actions"] = len(all_group_actions)
        stats["background_contact_unique_group_actions"] = len(affected_bg)
        stats["background_unique_group_actions"] = len(all_bg_actions)
    answer = {"parents": len(cases), "equal_endpoints": len(endpoint),
              "groups": len({c["group"] for c in cases}), "clock_s": DT, "fine_interpolation_s": DT / SUBSTEPS,
              "shapely_version": upstream().shapely.__version__, "per_horizon": summary,
              "endpoint_errors": dict(endpoint_errors), "prefix_contact_cases": sum(first_seen.values()),
              "native_prefix_parity": prefix_replay, "background_sample_groups": sorted(sample),
              "source_sha256": {str(p): sha(p) for p in (ENV, SCORE, UTILS, KINEMATIC, manifest, endpoints, menu,
                                                         BANK / "pairs.json", Path(__file__))},
              "rows": per_case}
    save_json(output, answer)
    if endpoint_errors or sum(first_seen.values()) or any(
            any(s[k] for k in ("contact_mismatch", "first_step_mismatch", "choice_mismatch"))
            or any(s[k] > 1e-8 for k in ("score_max_abs_delta", "clearance_max_abs_delta_m", "path_max_abs_delta_m"))
            for s in summary.values()):
        raise ValueError("Independent physical acceptance failed; inspect the written receipt")
    print(json.dumps({h: summary[h] for h in HORIZONS}, indent=2), flush=True)
    return answer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=INPUT / "manifest.json")
    parser.add_argument("--endpoints", type=Path, default=INPUT / "equal-endpoints.json")
    parser.add_argument("--menu", type=Path, default=RESULT / "common-menu.json")
    parser.add_argument("--output", type=Path, default=RESULT / "physics-validation.json")
    parser.add_argument("--background-per-dataset", type=int, default=2)
    args = parser.parse_args()
    verify(args.manifest, args.endpoints, args.menu, args.output, args.background_per_dataset)
