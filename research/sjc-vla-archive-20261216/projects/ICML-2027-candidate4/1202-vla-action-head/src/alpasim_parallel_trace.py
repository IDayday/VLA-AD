"""Fingerprint complete AlpaSim replay transcripts without reading scores."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from struct import Struct

from alpasim_audit import MATCHED_FIRST, inspect_rollout
from alpasim_contract import CAMERA, DRIVER_RPC_VERSIONS, SIM_RPC_VERSIONS, digest


LENGTH = Struct(">I")
MAX_MESSAGE = 64 * 1024 * 1024
FORBIDDEN = {"ground_truth_request", "vectorized_observation"}
REQUIRED = {
    "rollout_metadata", "driver_session_request", "traffic_session_request",
    "driver_request", "driver_return", "driver_camera_image",
    "driver_ego_trajectory", "navigation_instruction", "route_request",
    "batch_render_request", "actor_poses", "controller_request",
    "controller_return", "physics_request", "physics_return",
}
STRIP = {
    "rollout_metadata": ("ego_rig_recorded_ground_truth_trajectory",),
    "driver_session_request": ("debug_info",),
    "navigation_instruction": ("debug_info",),
    "controller_return": ("solver_stats",),
}


def rows(path, hasher=None):
    from alpasim_grpc.v0.logging_pb2 import LogEntry

    with Path(path).open("rb") as source:
        while prefix := source.read(LENGTH.size):
            if len(prefix) != LENGTH.size:
                raise ValueError(f"Truncated record header in {path}")
            size, = LENGTH.unpack(prefix)
            if not 0 < size <= MAX_MESSAGE:
                raise ValueError(f"Invalid record size in {path}: {size}")
            data = source.read(size)
            if len(data) != size:
                raise ValueError(f"Truncated record in {path}")
            if hasher is not None:
                hasher.update(prefix)
                hasher.update(data)
            row = LogEntry.FromString(data)
            yield row.WhichOneof("log_entry"), row


def requested_length(path):
    kind, row = next(rows(path))
    if kind != "rollout_metadata":
        raise ValueError(f"Expected a frozen rollout metadata header: {path}")
    m = row.rollout_metadata.session_metadata
    return {"steps": m.n_sim_steps, "origin_us": m.start_timestamp_us,
            "render_start_us": m.render_start_timestamp_us, "dt_us": m.control_timestep_us}


def canonical(kind, message, uid):
    if "session_uuid" in message.DESCRIPTOR.fields_by_name:
        if message.session_uuid != uid:
            raise ValueError(f"Session mismatch in {kind}")
        message.ClearField("session_uuid")
    for name in STRIP.get(kind, ()):
        message.ClearField(name)
    if kind == "rollout_metadata":
        m = message.session_metadata
        if m.session_uuid != uid:
            raise ValueError("ASL metadata identifies a different rollout")
        m.ClearField("session_uuid")
        m.ClearField("nre_runid")
    elif kind == "driver_return":
        message.debug_info.ClearField("unstructured_debug_info")
    return message.SerializeToString(deterministic=True)


def fingerprint(receipt, arm_root):
    first, decisions, asl = inspect_rollout(receipt, arm_root)
    uid, seed, arm = receipt["rollout_uuid"], receipt["seed"], receipt["model"]
    if (tuple(receipt[k] for k in ("runtime", "renderer", "physics")) != SIM_RPC_VERSIONS
            or receipt["driver"] != DRIVER_RPC_VERSIONS[arm]):
        raise ValueError("Service versions differ from the frozen deployment")
    trace_path = arm_root / "input_trace" / f"{uid}.jsonl"
    trace = [json.loads(line) for line in trace_path.read_text().splitlines()]
    stable_trace = [{k: v for k, v in r.items() if k != "elapsed_s"} for r in trace]
    counts = Counter()
    streams = defaultdict(list)
    timestamps = defaultdict(list)
    setup = None
    asl_hash = sha256()
    for kind, row in rows(asl, asl_hash):
        if kind is None or kind in FORBIDDEN:
            raise ValueError(f"Unexpected or privileged ASL record {kind}")
        m = getattr(row, kind)
        counts[kind] += 1
        if kind == "rollout_metadata":
            t = m.session_metadata
            setup = {"steps": t.n_sim_steps, "origin_us": t.start_timestamp_us,
                     "render_start_us": t.render_start_timestamp_us, "dt_us": t.control_timestep_us,
                     "warmup_us": m.force_gt_duration}
        elif kind in {"driver_session_request", "traffic_session_request"} and m.random_seed != seed:
            raise ValueError(f"{kind} uses a different seed")
        elif kind == "driver_camera_image":
            f = m.camera_image
            if f.logical_id != CAMERA or not f.image_bytes:
                raise ValueError("Expected every frozen camera payload")
            timestamps[kind].append(f.frame_end_us)
        elif kind == "driver_request":
            if m.renderer_data:
                raise ValueError("Unexpected auxiliary render data in a driver request")
            timestamps[kind].append(m.time_now_us)
        elif kind == "driver_return":
            if len(m.trajectory.poses) != 9 or len(m.debug_info.sampled_trajectories) != 1:
                raise ValueError("Expected one applied and one logged single-plan trajectory")
        elif kind == "actor_poses":
            timestamps[kind].append(m.timestamp_us)
            if sum(p.actor_id == "EGO" for p in m.actor_poses) != 1:
                raise ValueError("Every physical tick must identify one ego body")
        streams[kind].append(sha256(canonical(kind, m, uid)).hexdigest())
    if (not REQUIRED.issubset(counts) or any(counts[k] != 1 for k in
           ("rollout_metadata", "driver_session_request", "traffic_session_request"))
            or counts["driver_request"] != decisions or counts["driver_return"] != decisions
            or counts["controller_request"] != counts["controller_return"]
            or counts["physics_request"] != counts["physics_return"]
            or not set(r["camera_us"] for r in trace).issubset(timestamps["driver_camera_image"])):
        raise ValueError(f"Incomplete full-duration replay transcript for {asl}")
    if any(a >= b for times in timestamps.values() for a, b in zip(times, times[1:])):
        raise ValueError(f"Non-monotonic simulated clocks in {asl}")
    result = dict(clip=receipt["clip_id"], seed=seed, arm=arm, setup=setup, counts=dict(counts),
                  first={k: first[k] for k in MATCHED_FIRST}, trace=stable_trace, streams=dict(streams))
    artifact = Path(receipt["rollout_directory"]) / "metrics.parquet"
    details = {"rollout_uuid": uid, "seconds": receipt["seconds"], "asl": str(asl),
               "asl_bytes": asl.stat().st_size, "asl_sha256": asl_hash.hexdigest(), "trace_sha256": digest(trace_path),
               "semantic_fingerprint_sha256": sha256(json.dumps(result, sort_keys=True).encode()).hexdigest(),
               "evaluator_artifact_bytes": artifact.stat().st_size,
               "decision_wall_seconds": sum(float(r["elapsed_s"]) for r in trace)}
    return result, details


def first_mismatch(a, b):
    for field in ("clip", "seed", "arm", "setup", "first"):
        if a[field] != b[field]:
            return {"field": field}
    if a["trace"] != b["trace"]:
        row = next((i for i, (x, y) in enumerate(zip(a["trace"], b["trace"])) if x != y),
                   min(len(a["trace"]), len(b["trace"])))
        return {"field": "driver_trace", "first_row": row}
    for kind in sorted(a["streams"].keys() | b["streams"].keys()):
        x, y = a["streams"].get(kind, []), b["streams"].get(kind, [])
        if x != y:
            row = next((i for i, (left, right) in enumerate(zip(x, y)) if left != right), min(len(x), len(y)))
            return {"field": kind, "first_row": row, "baseline_count": len(x), "parallel_count": len(y)}
    return None
