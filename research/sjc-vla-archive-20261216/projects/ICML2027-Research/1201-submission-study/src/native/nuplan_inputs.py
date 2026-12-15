"""Freeze Qwen history derived from real nuPlan camera and past-only ego records."""

import argparse
from contextlib import closing
import math
from pathlib import Path

import numpy as np

from archive_audit import ROOT, fingerprint, read_json, write_json
from nuplan_media import CAMERAS, SLOTS, connection, exposures


MAP_ROOT = "/mnt/data/navsim/maps"
MAP_VERSION = "nuplan-maps-v1.0"
HISTORY = np.arange(-1_500_000, 1, 100_000)
ROUTE_LOOKAHEAD_M = 30
ROUTE_TURN_RAD = math.radians(22.5)
TRAIN_MEDIA = Path("/mnt/data/nuplan-full/unzip")
SALT = "icml27-native-nuplan-actions-20261201"


def angle_delta(end, start):
    return math.remainder(end - start, 2 * math.pi)


def row_yaw(row):
    return math.atan2(2 * (row["qw"] * row["qz"] + row["qx"] * row["qy"]),
                      1 - 2 * (row["qy"] ** 2 + row["qz"] ** 2))


def ego_history(conn, token, when):
    before = conn.execute("""
        SELECT l.timestamp, e.x, e.y, e.qw, e.qx, e.qy, e.qz, e.vx, e.vy, e.acceleration_x, e.acceleration_y
        FROM lidar_pc l JOIN ego_pose e ON e.token=l.ego_pose_token
        WHERE l.timestamp BETWEEN ? AND ? ORDER BY l.timestamp, l.token
        """, (when - 1_650_000, when)).fetchall()
    t = np.asarray([r["timestamp"] - when for r in before])
    if not len(t) or t[0] > HISTORY[0] or t[-1] != 0 or np.any(np.diff(t) <= 0) or np.diff(t).max() > 75_000:
        raise ValueError(f"Missing causal 20-Hz rear axle history for {token}")
    absolute = np.column_stack((
        [r["x"] for r in before], [r["y"] for r in before], np.unwrap([row_yaw(r) for r in before]),
        [r["vx"] for r in before], [r["vy"] for r in before],
        [r["acceleration_x"] for r in before], [r["acceleration_y"] for r in before],
    ))
    aligned = np.column_stack([np.interp(HISTORY, t, col) for col in absolute.T])
    x, y, heading = aligned[-1, :3]
    c, s = np.cos(heading), np.sin(heading)
    centered = (aligned[:, :2] - aligned[-1, :2]) @ np.array([[c, -s], [s, c]])
    local_yaw = np.arctan2(np.sin(aligned[:, 2] - heading), np.cos(aligned[:, 2] - heading))
    return {"absolute_rear_axle": [x, y, float(angle_delta(heading, 0.0))],
            "ego_history_offsets_us": HISTORY.tolist(), "lidar_times_us": (t + when).tolist(),
            "history": np.column_stack((centered, local_yaw)).tolist(),
            "velocity": aligned[:, 3:5].tolist(), "acceleration": aligned[:, 5:7].tolist()}


def direction(case, rear_axle):
    from nuplan.common.actor_state.state_representation import Point2D
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer
    from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
    from shapely.geometry import Point

    route = case["roadblock_ids"]
    api = get_maps_api(MAP_ROOT, MAP_VERSION, case["city"])
    x, y, yaw = rear_axle
    close = api.get_proximal_map_objects(Point2D(x, y), 12.0,
                                         [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR])
    nearby = [edge for edges in close.values() for edge in edges if edge.get_roadblock_id() in route]
    point = Point(x, y)

    def heading_at(line, length):
        a = line.interpolate(max(0, length - 0.5))
        b = line.interpolate(min(line.length, length + 0.5))
        return math.atan2(b.y - a.y, b.x - a.x)

    choices = []
    for edge in nearby:
        line = edge.baseline_path.linestring
        if line.length <= 1.0:
            continue
        origin = line.project(point)
        circle = abs(angle_delta(heading_at(line, origin), yaw))
        if circle < math.pi / 3:
            choices.append((line.distance(point) + 2 * circle, str(edge.id), edge, origin))
    if not choices:
        raise ValueError(f"No observed route lane at anchor {case['token']}")
    _, _, edge, offset = min(choices)
    current = edge.baseline_path.linestring
    distance = offset + ROUTE_LOOKAHEAD_M
    used = [str(edge.id)]
    while distance > current.length:
        last_heading = heading_at(current, current.length)
        route_index = route.index(edge.get_roadblock_id())
        continuations = []
        for candidate in edge.outgoing_edges:
            block = candidate.get_roadblock_id()
            candidate_line = candidate.baseline_path.linestring
            if block not in route[route_index:route_index + 2] or str(candidate.id) in used or candidate_line.length <= .3:
                continue
            delta = abs(angle_delta(heading_at(candidate_line, 0), last_heading))
            continuations.append((route.index(block, route_index), delta, str(candidate.id), candidate))
        if not continuations:
            break
        _, _, _, edge = min(continuations)
        distance -= current.length
        current = edge.baseline_path.linestring
        used.append(str(edge.id))
    delta = angle_delta(heading_at(current, min(distance, current.length)), yaw)
    command = "left" if delta > ROUTE_TURN_RAD else "right" if delta < -ROUTE_TURN_RAD else "straight"
    return {"command": command, "lane_ids": used, "heading_change_rad": delta,
            "requested_lookahead_m": ROUTE_LOOKAHEAD_M, "map_version": MAP_VERSION,
            "available": distance <= current.length}


def media_tree(case):
    db = Path(case["db"])
    matches = [root for root in sorted(TRAIN_MEDIA.glob("nuplan-v1.1_train_camera_*")) if (root / db.stem).is_dir()]
    if len(matches) != 1:
        raise ValueError(f"{case['token']} has {len(matches)} train camera roots")
    observations = exposures(db, case["token"], case["timestamp_us"])
    return {camera: [{**row, **fingerprint(matches[0] / row["relative_path"]),
                      "local_path": str(matches[0] / row["relative_path"])} for row in observations[camera]]
            for camera in CAMERAS}


def seed(kind, token, index):
    import hashlib
    hex_digest = hashlib.sha256(f"{SALT}/{kind}/{token}/{index}".encode()).hexdigest()
    return int(hex_digest[:8], 16)


def build(manifest, output, media_receipt, *, skip_unavailable=False):
    source = read_json(manifest)
    media = read_json(media_receipt) if media_receipt else None
    if media and media["manifest"] != fingerprint(manifest):
        raise ValueError("Camera receipt belongs to different scenarios")
    cases, unavailable, all_seeds = [], {}, set()
    for case in source["scenarios"]:
        token = case["token"]
        try:
            with closing(connection(case["db"])) as conn:
                history = ego_history(conn, token, case["timestamp_us"])
            route = direction(case, history["absolute_rear_axle"])
            images = ({camera: [{**row, **media["exposures"][row["relative_path"]]}
                                 for row in media["scenarios"][token][camera]]
                       for camera in CAMERAS} if media else media_tree(case))
        except (ValueError, OSError, KeyError) as exc:
            if not skip_unavailable:
                raise
            unavailable[token] = str(exc)
            continue
        action_seeds = [seed("action", token, i) for i in range(3)]
        text_seeds = [seed("language", token, i) for i in range(2)]
        seeds = {*action_seeds, *text_seeds}
        if len(seeds) != 5 or seeds & all_seeds:
            raise ValueError("Unexpected seed duplication")
        all_seeds.update(seeds)
        cases.append({"token": token, "recording": case["recording"], "scene": case["scene"], "db": case["db"],
                      "timestamp_us": case["timestamp_us"], "city": case["city"], "image_offsets_us": list(SLOTS),
                      "images": images, "route": route, "ego": history,
                      "action_seeds": action_seeds, "text_seeds": text_seeds, "source": case})
    if not cases or len({row["recording"] for row in cases}) != len(cases):
        raise ValueError("Input board must have one scene per distinct complete recording")
    value = {"dataset": "nuPlan camera + route", "split": source["split"], "source": fingerprint(manifest),
             "code": fingerprint(Path(__file__)), "media_receipt": fingerprint(media_receipt) if media else None,
             "seed_salt": SALT, "cases": cases, "unavailable": unavailable}
    if output.exists() and read_json(output) != value:
        raise ValueError(f"Existing frozen input has changed: {output}")
    write_json(output, value)
    print(f"froze {len(cases)} complete recording inputs, {len(unavailable)} unavailable", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--media", type=Path)
    cli.add_argument("--skip-unavailable", action="store_true")
    args = cli.parse_args()
    build(args.manifest, args.output, args.media, skip_unavailable=args.skip_unavailable)
