"""AlpaSim driver for the pinned PufferDrive checkpoint using its native shadow env."""

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import grpc
import numpy as np
import torch
import yaml
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from alpasim_grpc import API_VERSION_MESSAGE
from alpasim_grpc.v0 import common_pb2 as common, egodriver_pb2 as driver, egodriver_pb2_grpc as rpc
from alpasim_utils.artifact import Artifact
from alpasim_utils.geometry import Pose, pose_from_grpc, pose_to_grpc_at_time
from alpasim_utils.types import parse_scene_key
from data_utils.mirror_map_bin import write_bin
from pufferlib.ocean import torch as puffer_model
from pufferlib.ocean.cosim.arch import shadow_env_kwargs
from pufferlib.ocean.cosim.goals import RouteGoalWindow, route_goals_from_xy
from pufferlib.ocean.cosim.nuplan_bridge import (
    DEFAULT_ARCH, FAR_AWAY, LANE_SURFACE_STREET, MISC_CROSSWALK,
    ROAD_EDGE_BOUNDARY, ROAD_LINE_BROKEN_WHITE, _road_entry,
)
from pufferlib.ocean.drive.drive import Drive
from pufferlib.pytorch import ACTION_SELECT_MEAN, sample_logits
from trajdata.maps.vec_map_elements import MapElementType

from privileged_map import lane_speed_limits, static_controls
from recorded_traffic import RecordedTraffic


PARTNERS = 63
STEP_US = 100_000
HORIZON = 20
STOPPED_SPEED_MPS = 0.2  # PufferDrive constants.h: AGENT_STOPPED_SPEED_THRESHOLD


def xyz(value):
    return np.array((value.x, value.y, value.z))


def heading(pose):
    x, y, z, w = pose.quat
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def unique_steps(points):
    points = np.asarray(points, dtype=np.float64)
    points = points[np.all(np.isfinite(points), axis=1)]
    if len(points) < 2:
        return points
    return points[np.r_[True, np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1) > 1e-3]]


def road_record(index, kind, polyline, **kwargs):
    record = _road_entry(index, kind, polyline[:, :2], **kwargs)
    record["z"] = polyline[:, 2].tolist()
    return record


def make_map(artifact, bin_path, clip, privileged=False):
    vector_map = artifact.map
    if vector_map is None:
        raise ValueError(f"No vector map for {clip}")

    lanes = [(lane, unique_steps(lane.center.xyz)) for lane in
             vector_map.elements[MapElementType.ROAD_LANE].values()]
    lanes = [(lane, points) for lane, points in lanes if len(points) >= 2]
    if not lanes:
        raise ValueError(f"No usable vector lanes for {clip}")
    lane_ids = {lane.id: i for i, (lane, _) in enumerate(lanes)}
    limits = lane_speed_limits(artifact, vector_map) if privileged else {}
    controls = static_controls(vector_map, lane_ids) if privileged else []
    roads = []
    edges = ([], [], [])
    sides = []
    for index, (lane, center) in enumerate(lanes):
        incoming = sorted(lane_ids[value] for value in lane.prev_lanes if value in lane_ids)
        outgoing = sorted(lane_ids[value] for value in lane.next_lanes if value in lane_ids)
        road = road_record(index, LANE_SURFACE_STREET, center, entry=incoming, exit_=outgoing,
                           speed_limit=limits.get(lane.id, -1))
        distances = []
        for boundary in (lane.left_edge, lane.right_edge):
            if boundary is not None and len(boundary.xyz) >= 2:
                points = unique_steps(boundary.xyz)
                if len(points) >= 2:
                    sides.append(points)
                    distances.append(cKDTree(points[:, :2]).query(center[:, :2])[0])
        width = np.full(len(center), 3.5) if not distances else sum(distances) * (2 / len(distances))
        road["widths"] = np.clip(width, 2.0, 8.0).astype(np.float32).tolist()
        roads.append(road)
        for target in outgoing:
            edges[0].append(index)
            edges[1].append(target)
            edges[2].append(max(1.0, road["length"]))
    for points in sides:
        roads.append(road_record(len(roads), ROAD_LINE_BROKEN_WHITE, points))
    for kind, mapping in ((ROAD_EDGE_BOUNDARY, MapElementType.ROAD_EDGE),
                          (MISC_CROSSWALK, MapElementType.PED_CROSSWALK)):
        for segment in vector_map.elements.get(mapping, {}).values():
            geometry = getattr(segment, "polyline", getattr(segment, "polygon", None))
            if geometry is not None:
                points = unique_steps(geometry.xyz)
                if len(points) >= 2:
                    roads.append(road_record(len(roads), kind, points))
    n = len(lanes)
    graph = csr_matrix((edges[2], (edges[0], edges[1])), shape=(n, n))
    distances = shortest_path(graph, method="D", directed=True)
    distances[~np.isfinite(distances)] = -1
    write_bin({
        "agents": [], "roads": roads, "traffic": controls, "objects": [],
        "lane_graph": {"n": n, "lane_ids": range(n), "distances": distances.ravel()},
        "scenario_id": clip.encode().ljust(128, b"\0"),
        "dataset_name": b"nurec".ljust(32, b"\0"),
        "log_length": 0, "log_dt": 0.0, "objects_of_interest": (), "tracks_to_predict": (),
        "has_phase_section": True, "has_width_section": True,
    }, bin_path)
    return {"map_source": artifact.map_source, "lanes": n, "map_elements": len(roads),
            "lane_successor_edges": len(edges[0]), "timed_signal_states": "unavailable",
            "lanes_with_speed_limit": len(lane_ids.keys() & limits.keys()), "static_controls": len(controls)}


def route_goals(route, ego_rig, center, last_endpoint):
    points = unique_steps(np.array([xyz(pt) for pt in route.waypoints]).reshape(-1, 3))
    points = Rotation.from_quat(ego_rig.quat).apply(points) + ego_rig.vec3
    if len(points) <= 1:
        # RECORDED routes are deliberately padded with NaNs near their end.
        # A single finite point is still a usable terminal goal. If the terminal
        # point is already behind the ego, ask the policy to settle in place.
        endpoint = points[0] if len(points) else last_endpoint
        forward = Rotation.from_quat(center.quat).apply([1.0, 0.0, 0.0])
        target = center.vec3 if endpoint is None or np.dot(endpoint - center.vec3, forward) < 0 else endpoint
        goals = route_goals_from_xy(target[None, :2], target[None, 2], origin_xy=center.vec3[:2])
        return goals, endpoint, True
    lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1))]
    target = np.arange(20.0, lengths[-1], 20.0)
    if not len(target) or lengths[-1] - target[-1] > 5.0:
        target = np.r_[target, lengths[-1]]
    anchors = np.column_stack([np.interp(target, lengths, points[:, c]) for c in range(3)])
    return route_goals_from_xy(anchors[:, :2], anchors[:, 2], origin_xy=center.vec3[:2]), points[-1], False


def partners(obstacles, rig, timestamp):
    rotation = Rotation.from_quat(rig.quat)
    rows = []
    for obj in obstacles:
        history = obj.trajectory.poses
        if not history or timestamp - history[-1].timestamp_us > 200_000:
            continue
        if any(p.timestamp_us > timestamp for p in history):
            raise ValueError("AlpaSim vector observation contains a future actor pose")
        last = pose_from_grpc(history[-1].pose)
        velocity = np.zeros(3)
        if len(history) >= 2 and not obj.is_static:
            recent = history[max(0, len(history) - 4)]
            interval = (history[-1].timestamp_us - recent.timestamp_us) / 1e6
            if interval > 0:
                velocity = (last.vec3 - pose_from_grpc(recent.pose).vec3) / interval
        position = rotation.apply(last.vec3) + rig.vec3
        yaw = heading(rig @ last)
        rows.append((np.dot(last.vec3[:2], last.vec3[:2]), position, yaw, rotation.apply(velocity),
                     max(0.25, obj.aabb.size_x), max(0.25, obj.aabb.size_y)))
    rows.sort(key=lambda row: row[0])
    state = np.zeros((PARTNERS, 8), dtype=np.float32)
    state[:, :3] = FAR_AWAY
    state[:, 6:] = 1.0
    for i, (_, pos, yaw, velocity, length, width) in enumerate(rows[:PARTNERS]):
        state[i] = (*pos, yaw, *velocity[:2], length, width)
    return state


class Session:
    def __init__(self, request, map_path, config, recorded_traffic=None):
        self.seed = request.random_seed
        vehicle = request.rollout_spec.vehicle
        self.rig_to_center = pose_from_grpc(vehicle.rig_to_bounding_box)
        self.dimensions = (vehicle.bounding_box.size_x, vehicle.bounding_box.size_y)
        self.motion = self.route = self.vector = None
        self.steps = 0
        self.seconds_stopped = 0.0
        self.last_endpoint = None
        self.terminal_route_steps = 0
        self.recorded_traffic = recorded_traffic
        self.recorded_actor_frames = 0
        self.env = Drive(**shadow_env_kwargs(config, defaults=DEFAULT_ARCH, overrides={
            "map_dir": str(map_path), "num_maps": 1, "num_agents": 1,
            "min_agents_per_env": 1, "cosim_partner_slots": PARTNERS,
            "goal_source": "external", "goal_reach_requires_speed": True,
            "dt": STEP_US / 1e6, "scenario_length": 5000,
            "resample_frequency": 0, "termination_mode": 0, "eval_mode": False,
            "collision_behavior": "ignore", "offroad_behavior": "ignore",
            "traffic_light_behavior": "ignore",
        }), seed=int(self.seed))
        self.env.reset(seed=int(self.seed))
        length, width = (np.array([v], np.float32) for v in self.dimensions)
        self.env.set_agent_sizes(np.array([0], np.int32), length, width)

    @torch.inference_mode()
    def predict(self, request, checkpoint, policy):
        timestamp = request.time_now_us
        if not self.motion or not self.route:
            raise ValueError("Missing ego state or route")
        observation_times = [self.motion.trajectory.poses[-1].timestamp_us, self.route.timestamp_us]
        if self.recorded_traffic is None:
            if not self.vector:
                raise ValueError("Missing actor observation")
            observation_times.append(self.vector.timestamp_us)
        if any(t != timestamp for t in observation_times):
            raise ValueError(f"Unsynchronized teacher observation at {timestamp}")
        rig = pose_from_grpc(self.motion.trajectory.poses[-1].pose)
        center = rig @ self.rig_to_center
        yaw = heading(center)
        rotation = Rotation.from_quat(rig.quat)
        dynamics = self.motion.dynamic_states[-1]
        omega = xyz(dynamics.angular_velocity)
        velocity = rotation.apply(xyz(dynamics.linear_velocity) + np.cross(omega, self.rig_to_center.vec3))
        longitudinal_accel = dynamics.linear_acceleration.x
        ego_data = np.array([*center.vec3, yaw, *velocity[:2], omega[2], longitudinal_accel], np.float32)
        slot = np.array([0], np.int32)
        if np.linalg.norm(velocity[:2]) < STOPPED_SPEED_MPS:
            self.seconds_stopped += STEP_US / 1e6
        else:
            self.seconds_stopped = 0.0
        self.env.set_agent_states(slot, *ego_data[:, None], seconds_stopped=[self.seconds_stopped])
        indices = np.arange(1, PARTNERS + 1, dtype=np.int32)
        zero = np.zeros(PARTNERS, np.float32)
        if self.recorded_traffic is None:
            actor_state = partners(self.vector.obstacles, rig, timestamp)
            actor_frames = np.repeat(actor_state[None], HORIZON, axis=0)
            offsets = (np.arange(HORIZON) * (STEP_US / 1e6)).astype(np.float32)[:, None, None]
            actor_frames[..., :2] += offsets * actor_state[None, :, 4:6]
        else:
            actor_frames, count = self.recorded_traffic.window(timestamp, center.vec3[:2], PARTNERS, FAR_AWAY)
            self.recorded_actor_frames += count
        targets, self.last_endpoint, terminal = route_goals(self.route, rig, center, self.last_endpoint)
        self.terminal_route_steps += int(terminal)
        goals = RouteGoalWindow(self.env, targets, sliding=True)
        goals.sync(*center.vec3[:2], yaw)
        if policy is None:
            policy = puffer_model.Drive(self.env, **checkpoint[0]["policy"])
            policy.load_state_dict(checkpoint[1], strict=True)
            policy.eval()
        points = [self.motion.trajectory.poses[-1]]
        yaw0 = heading(center)
        center_rotation = Rotation.from_quat(center.quat)
        center_to_rig = self.rig_to_center.inverse()
        for i, actor_state in enumerate(actor_frames):
            self.env.set_agent_sizes(indices, actor_state[:, 6], actor_state[:, 7])
            self.env.set_agent_states(indices, actor_state[:, 0], actor_state[:, 1], actor_state[:, 2],
                                      actor_state[:, 3], actor_state[:, 4], actor_state[:, 5], zero, zero)
            obs = self.env.recompute_observations()
            logits, _ = policy.forward_eval(torch.from_numpy(obs))
            action, _, _, continuous = sample_logits(
                logits, action_selection=ACTION_SELECT_MEAN, env_continuous=True, policy=policy)
            action = continuous if continuous is not None else action
            self.env.step(action.numpy().reshape(1, -1))
            state = self.env.get_global_agent_state()
            yaw = float(state["heading"][0])
            raw_pos = [state["x"][0], state["y"][0], float(center.vec3[2])]
            quaternion = (Rotation.from_rotvec([0.0, 0.0, yaw - yaw0]) * center_rotation).as_quat()
            next_center = Pose.from_denormalized_quat(np.array(raw_pos, np.float32), quaternion.astype(np.float32))
            points.append(pose_to_grpc_at_time(next_center @ center_to_rig, timestamp + (i + 1) * STEP_US))
        self.steps += 1
        return driver.DriveResponse(trajectory=common.Trajectory(poses=points)), policy


class PufferService(rpc.EgodriverServiceServicer):
    def __init__(self, plan_path, checkpoint, cache):
        self.plan = json.loads(plan_path.read_text())
        config = yaml.safe_load(checkpoint.with_name("config.yaml").read_text())
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.checkpoint = config, weights
        self.cache = cache
        self.cache.mkdir(parents=True, exist_ok=True)
        self.sessions = {}
        self.policy = None
        self.recorded_traffic = None
        self.traffic_asset = None
        self.privileged_map = self.plan["policy_variant"] == "trace-privileged-2s"
        self.use_recorded_traffic = self.privileged_map or self.plan["policy_variant"] == "trace-replay-2s"

    def get_version(self, request, context):
        version = "pufferdrive-3.0-trace"
        if self.privileged_map:
            version += "-privileged"
        elif self.use_recorded_traffic:
            version += "-replay"
        return common.VersionId(version_id=version, git_hash="af512f01099c834bcbc8e70eb4612809078b9fe9",
                                grpc_api_version=API_VERSION_MESSAGE)

    def start_session(self, request, context):
        clip, _ = parse_scene_key(request.debug_info.scene_id)
        asset = self.plan["scenes"][clip]["uuid"]
        artifact = Artifact(str(Path(self.plan["scene_root"]) / f"{asset}.usdz"))
        bin_path = self.cache / f"{asset}.bin"
        if not bin_path.exists():
            staged = bin_path.with_suffix(".part")
            info = make_map(artifact, staged, clip, self.privileged_map)
            staged.replace(bin_path)
            print(json.dumps({"clip": clip, **info}), flush=True)
        traffic = None
        if self.use_recorded_traffic:
            # Grouped seeds for one scene share the raw tracks. AUTO supplies
            # the same first policy timestamp on each seed.
            if self.traffic_asset != asset:
                self.recorded_traffic = RecordedTraffic(artifact, STEP_US, HORIZON,
                                                        self.plan["min_traffic_duration_us"])
                self.traffic_asset = asset
            traffic = self.recorded_traffic
        self.sessions[request.session_uuid] = Session(request, bin_path, self.checkpoint[0], traffic)
        return common.SessionRequestStatus()

    def close_session(self, request, context):
        session = self.sessions.pop(request.session_uuid, None)
        if session is not None:
            session.env.close()
            print(json.dumps({"session": request.session_uuid, "decisions": session.steps,
                              "terminal_route_steps": session.terminal_route_steps,
                              "recorded_actor_frames": session.recorded_actor_frames}), flush=True)
        return common.Empty()

    def submit_egomotion_observation(self, request, context):
        self.sessions[request.session_uuid].motion = request
        return common.Empty()

    def submit_vectorized_observation(self, request, context):
        self.sessions[request.session_uuid].vector = request
        return common.Empty()

    def submit_route(self, request, context):
        self.sessions[request.session_uuid].route = request.route
        return common.Empty()

    def submit_image_observation(self, request, context):
        return common.Empty()

    def submit_navigation(self, request, context):
        return common.Empty()

    def drive(self, request, context):
        output, self.policy = self.sessions[request.session_uuid].predict(request, self.checkpoint, self.policy)
        return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    server = grpc.server(ThreadPoolExecutor(max_workers=4), options=(("grpc.max_receive_message_length", 64 << 20),))
    rpc.add_EgodriverServiceServicer_to_server(PufferService(args.plan, args.checkpoint, args.cache), server)
    if not server.add_insecure_port(f"127.0.0.1:{args.port}"):
        raise RuntimeError(f"Cannot bind AlpaSim driver port {args.port}")
    server.start()
    server.wait_for_termination()


if __name__ == "__main__":
    main()
