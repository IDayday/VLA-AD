"""Compare frozen AlpaSim replay physics and policy actions without opening official scores."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from PIL import Image

from alpasim_audit import config_identity, inspect_rollout
from alpasim_contract import CAMERA, TASK, digest, read, task_path, write
from alpasim_parallel_gate import ARMS, REFERENCE, case_receipts, collect_phase, load_panel
from alpasim_parallel_trace import canonical, rows


REAL = TASK / "runtime/alpasim-parallel-dsw"
REPEAT = TASK / "runtime/alpasim-parallel-dsw-repeat"
CAM_KEY = "camera"
POSES = ("policy_plan", "applied_controller_plan", "controller_pose", "physics_ground_corrected_pose",
         "ego_actor_pose", "other_actor_pose")
REPEATED_POSES = ("policy_plan", "applied_controller_plan", "controller_pose", "physics_ground_corrected_pose")
DYNAMICS = ("controller_dynamic_state", "driver_observed_dynamic_state")
DYN_NAMES = ("linear_velocity", "angular_velocity", "linear_acceleration", "angular_acceleration")


def pose_data(pose):
    v, q = pose.vec, pose.quat
    return (v.x, v.y, v.z, q.w, q.x, q.y, q.z)


def dynamics_data(state):
    return tuple(getattr(getattr(state, field), axis) for field in DYN_NAMES for axis in ("x", "y", "z"))


def set_once(target, key, value):
    if key in target:
        raise ValueError(f"Repeated ASL semantic record key: {key}")
    target[key] = value


def trajectory(dest, traj, anchor):
    if isinstance(anchor, int):
        anchor = (anchor,)
    for p in traj.poses:
        set_once(dest, (*anchor, p.timestamp_us), pose_data(p.pose))


def packet_hash(value):
    return sha256(value).hexdigest()


def extract(receipt, home):
    first, decisions, asl = inspect_rollout(receipt, home)
    uid = receipt["rollout_uuid"]
    h = sha256()
    poses = {k: {} for k in POSES}
    dynamic = {k: {} for k in DYNAMICS}
    counts = Counter()
    observed_packets = []
    event = defaultdict(dict)
    semantic = defaultdict(list)
    render = {}
    render_by_track = {}
    images = {}
    query = []
    decision = 0
    body_clock = []
    physics_occurrence = Counter()
    trace_source = home / "input_trace" / f"{uid}.jsonl"
    trace = [{k: v for k, v in json.loads(line).items() if k != "elapsed_s"}
             for line in trace_source.read_text().splitlines()]
    metadata = None
    physics_last = None
    for kind, row in rows(asl, h):
        counts[kind] += 1
        m = getattr(row, kind)
        if kind == "rollout_metadata":
            meta = m.session_metadata
            metadata = {"origin_us": meta.start_timestamp_us, "render_start_us": meta.render_start_timestamp_us,
                        "steps": meta.n_sim_steps, "dt_us": meta.control_timestep_us, "warmup_us": m.force_gt_duration}
        elif kind == "driver_request":
            query.append(m.time_now_us)
            set_once(event["driver_request_query_time_us"], m.time_now_us, m.time_query_us)
        elif kind == "driver_return":
            if len(query) != decision+1:
                raise ValueError("Unexpected driver RPC ordering")
            anchor = query[decision]
            trajectory(poses["policy_plan"], m.trajectory, anchor)
            set_once(event["driver_terminate_session"], anchor, bool(m.terminate_session))
            decision += 1
        elif kind == "controller_request":
            anchor = m.state.timestamp_us
            trajectory(poses["applied_controller_plan"], m.planned_trajectory_in_rig, anchor)
            set_once(event["controller_coerce_dynamics"], m.future_time_us, bool(m.coerce_dynamic_state))
        elif kind == "controller_return":
            if not m.states:
                raise ValueError("Frozen controller must provide real propagated states")
            anchor = m.states[-1].timestamp_us
            for s in m.states:
                set_once(poses["controller_pose"], (anchor, s.timestamp_us), pose_data(s.pose_local_to_rig))
                set_once(dynamic["controller_dynamic_state"], (anchor, s.timestamp_us), dynamics_data(s.dynamic_state))
            value = (m.solver_stats.solve_count, m.solver_stats.failed_solve_count) if m.HasField("solver_stats") else None
            set_once(event["controller_MPC_solve_and_failed_counts"], anchor, value)
        elif kind == "physics_request":
            key = (m.future_us, m.now_us)
            physics_occurrence[key] += 1
            physics_last = (*key, physics_occurrence[key])
        elif kind == "physics_return":
            if physics_last is None:
                raise ValueError("Unmatched physics result")
            trajectory(poses["physics_ground_corrected_pose"], m.ego_trajectory_aabb, physics_last)
            set_once(event["physics_EGO_ground_status"], physics_last, list(m.ego_status))
            set_once(event["physics_other_ground_status"], physics_last, [p.status for p in m.other_poses])
            physics_last = None
        elif kind == "actor_poses":
            body_clock.append(m.timestamp_us)
            for actor in m.actor_poses:
                # Keys begin with simulated time, avoiding UUID/order as an alignment signal.
                part = "ego_actor_pose" if actor.actor_id == "EGO" else "other_actor_pose"
                key = (m.timestamp_us,) if part == "ego_actor_pose" else (m.timestamp_us, actor.actor_id)
                set_once(poses[part], key, pose_data(actor.actor_pose))
        elif kind == "driver_ego_trajectory":
            if len(m.trajectory.poses) != len(m.dynamic_states):
                raise ValueError("Driver-visible state/pose count mismatch")
            if m.trajectory.poses:
                anchor = m.trajectory.poses[-1].timestamp_us
                packet = []
                # Log packet number disambiguates repeated causal history reports.
                for p, s in zip(m.trajectory.poses, m.dynamic_states, strict=True):
                    state = dynamics_data(s)
                    set_once(dynamic["driver_observed_dynamic_state"],
                             (anchor, counts[kind], p.timestamp_us), state)
                    packet.append((p.timestamp_us, pose_data(p.pose), state))
                observed_packets.append((anchor, packet))
        elif kind == "batch_render_request":
            for item in m.items:
                request = item.request
                key = (request.frame_end_us, request.frame_start_us, item.camera_name)
                set_once(render, key, packet_hash(item.SerializeToString(deterministic=True)))
                if len({obj.track_id for obj in request.dynamic_objects}) != len(request.dynamic_objects):
                    raise ValueError("Render request contains a duplicate dynamic track ID")
                # Diagnose repeated-list ordering without granting equivalence to a changed renderer output.
                by_track = type(item)()
                by_track.CopyFrom(item)
                by_track.request.dynamic_objects.sort(key=lambda obj: obj.track_id)
                set_once(render_by_track, key, packet_hash(by_track.SerializeToString(deterministic=True)))
        elif kind == "driver_camera_image":
            camera = m.camera_image
            if camera.logical_id != CAMERA:
                raise ValueError("Unexpected camera in the frozen result")
            set_once(images, (camera.frame_end_us, camera.frame_start_us, camera.logical_id), camera.image_bytes)
        elif kind == "navigation_instruction":
            set_once(event["navigation_instruction"], m.timestamp_us, m.instruction_text)
        semantic[kind].append(packet_hash(canonical(kind, m, uid)))
    if (decision != decisions or metadata is None or physics_last is not None
            or len(body_clock) != len(poses["ego_actor_pose"]) or images.keys() != render.keys()
            or not np.all(np.diff(body_clock) > 0)):
        raise ValueError(f"Unexpected coverage of camera, physics, actor or policy records in {asl}")
    if any(not np.isfinite(np.asarray(list(v.values()))).all() for v in (*poses.values(), *dynamic.values())):
        raise ValueError(f"Non-finite frozen simulator state in {asl}")
    return dict(poses=poses, dynamic=dynamic, events=dict(event), images=images, render=render, render_by_track=render_by_track,
                counts=dict(counts), semantic=dict(semantic), metadata=metadata, trace=trace, query=query,
                observed_packets=observed_packets,
                first=first, source={"asl": str(asl), "sha256": h.hexdigest(), "uuid": uid,
                                    "receipt_seconds": receipt["seconds"], "trace_sha256": digest(trace_source)})


def values_first(a, b):
    all_keys = sorted(a.keys() | b.keys())
    found = [k for k in all_keys if a.get(k) != b.get(k)]
    if not found:
        return {"mismatched": 0, "first": None}
    k = found[0]
    return {"mismatched": len(found), "first": {"key": k, "left": a.get(k), "right": b.get(k)}}


def vector_difference(a, b, has_pose):
    keys = sorted(a.keys() & b.keys())
    if not keys:
        return {"comparable": 0, "only_left": len(a), "only_right": len(b), "differing_rows": 0}
    aa = np.asarray([a[k] for k in keys], dtype=float)
    bb = np.asarray([b[k] for k in keys], dtype=float)
    delta = aa - bb
    changed = np.any(delta != 0., axis=1)
    idx = np.flatnonzero(changed)
    first = None if not len(idx) else {"key": keys[idx[0]], "left": aa[idx[0]].tolist(), "right": bb[idx[0]].tolist()}
    result = {"comparable": len(keys), "only_left": len(a) - len(keys), "only_right": len(b) - len(keys),
              "differing_rows": len(idx), "first_numerical_difference": first}
    if has_pose:
        for name, v in (("xy_m", delta[:, :2]), ("xyz_m", delta[:, :3])):
            dist = np.linalg.norm(v, axis=1)
            k = int(np.argmax(dist))
            result["max_position_" + name] = {"distance": float(dist[k]), "key": keys[k]}
        na = np.linalg.norm(aa[:, 3:], axis=1)
        nb = np.linalg.norm(bb[:, 3:], axis=1)
        if np.any(na == 0) or np.any(nb == 0):
            raise ValueError("ASL contains an undefined rotation quaternion")
        qa = aa[:, 3:] / na[:, None]
        qb = bb[:, 3:] / nb[:, None]
        qb[np.einsum("ij,ij->i", qa, qb) < 0] *= -1
        angle = 4 * np.arctan2(np.linalg.norm(qa-qb, axis=1), np.linalg.norm(qa+qb, axis=1))
        k = int(np.argmax(angle))
        result["max_rotation_geodesic_rad"] = {"distance": float(angle[k]), "key": keys[k]}
        if a.keys() == b.keys():
            k = len(keys)-1
            result["last_common_pose"] = {"key": keys[k], "left": aa[k].tolist(), "right": bb[k].tolist(),
                                          "xy_distance_m": float(np.linalg.norm(delta[k,:2])),
                                          "xyz_distance_m": float(np.linalg.norm(delta[k,:3])),
                                          "rotation_geodesic_rad": float(angle[k])}
    else:
        group = delta.reshape(len(keys),4,3)
        distances = np.linalg.norm(group, axis=2)
        result["max_vector_norm_by_quantity"] = dict(zip(DYN_NAMES, distances.max(0).tolist(), strict=True))
        result["last_common_state"] = {"key": keys[-1], "left": aa[-1].tolist(), "right": bb[-1].tolist()}
    return result


def image_difference(left, right):
    a, b = left["images"], right["images"]
    render_a, render_b = left["render"], right["render"]
    by_track_a, by_track_b = left["render_by_track"], right["render_by_track"]
    common = set(a) & set(b)
    first_render = values_first(render_a, render_b)
    unequal = [k for k in sorted(common) if a[k] != b[k]]
    same_request = []
    for k in unequal:
        if render_a[k] == render_b[k]:
            with Image.open(BytesIO(a[k])) as x, Image.open(BytesIO(b[k])) as y:
                ax, bx = np.asarray(x), np.asarray(y)
            same_request.append({"key": k, "rgb_exactly_equal": np.array_equal(ax,bx),
                                 "pixel_count_differing": int((ax!=bx).any(-1).sum()) if ax.shape==bx.shape else None,
                                 "render_request_sha256": render_a[k],
                                 "encoded_sha256": [packet_hash(a[k]),packet_hash(b[k])]})
    first_payload = None
    earlier_pixel_identical = 0
    first_pixel = None
    for k in unequal:
        if first_payload is None:
            first_payload = {"key": k, "encoded_sha256": [packet_hash(a[k]), packet_hash(b[k])],
                             "render_request_identical_for_this_frame": render_a.get(k) == render_b.get(k)}
        with Image.open(BytesIO(a[k])) as x, Image.open(BytesIO(b[k])) as y:
            ax = np.asarray(x)
            bx = np.asarray(y)
            info = [{"format": image.format, "decoded_channel_extrema": image.getextrema(),
                     "encoded_bytes": len(payload)} for image, payload in ((x,a[k]),(y,b[k]))]
        if ax.shape != bx.shape:
            first_pixel = {"key": k, "left_shape": ax.shape, "right_shape": bx.shape}
            break
        change = np.not_equal(ax,bx)
        if not change.any():
            earlier_pixel_identical += 1
            continue
        at = tuple(int(v) for v in np.unravel_index(change.argmax(), change.shape))
        d = np.abs(ax.astype(np.int16) - bx.astype(np.int16))
        first_pixel = {"key": k, "row_col_channel": at, "left": int(ax[at]), "right": int(bx[at]),
                       "max_absolute_uint8_difference_in_first_changed_frame": int(d.max()),
                       "pixels_with_any_channel_difference": int(change.any(-1).sum()),
                       "total_pixels": int(change.shape[0] * change.shape[1]), "shape": ax.shape,
                       "render_request_identical_for_this_frame": render_a[k] == render_b[k],
                       "render_request_identical_after_sort_by_track_id": by_track_a[k] == by_track_b[k],
                       "image_material": info}
        break
    return {"comparable": len(common), "only_left": len(a) - len(common), "only_right": len(b) - len(common),
            "encoded_frames_different": len(unequal), "first_encoded_difference": first_payload,
            "first_decoded_pixel_difference": first_pixel, "earlier_encoded_differences_with_identical_pixels": earlier_pixel_identical,
            "different_images_with_byte_identical_request": same_request,
            "render_request": first_render, "render_request_after_sort_by_track_id": values_first(by_track_a,by_track_b)}


def first_used_camera_difference(left, right):
    images = [{key[0]: value for key,value in obs["images"].items()} for obs in (left,right)]
    for i, (a,b) in enumerate(zip(left["trace"], right["trace"])):
        time = [a["camera_us"],b["camera_us"]]
        payload = [images[j][t] for j,t in enumerate(time)]
        if time[0] == time[1] and payload[0] == payload[1]:
            continue
        with Image.open(BytesIO(payload[0])) as aa, Image.open(BytesIO(payload[1])) as bb:
            if time[0] == time[1] and np.array_equal(np.asarray(aa),np.asarray(bb)):
                continue
        history = [[packet for anchor,packet in run["observed_packets"] if anchor <= t]
                   for run,t in zip((left,right), time, strict=True)]
        return {"decision": i, "camera_time_us": time, "queries_us": [left["query"][i],right["query"][i]],
                "inference_seeds": [a["inference_seed"],b["inference_seed"]], "commands": [a["command"],b["command"]],
                "history_timestamps_match": a["history_us"] == b["history_us"],
                "causal_driver_pose_and_dynamics_packets_match": history[0] == history[1],
                "causal_driver_pose_and_dynamics_packets_compared": [len(v) for v in history],
                "image_sha256": [packet_hash(p) for p in payload]}
    return None


def event_summary(run):
    nonzero_ground = [(t,v) for t,v in run["events"]["physics_EGO_ground_status"].items() if any(v)]
    mpc = [v for v in run["events"]["controller_MPC_solve_and_failed_counts"].values() if v is not None]
    stops = [t for t,v in run["events"]["driver_terminate_session"].items() if v]
    actor = run["poses"]["ego_actor_pose"]
    k = max(actor)
    return {"log_field_counts": run["counts"], "driver_terminate_session_times_us": stops,
            "mpc_diagnostic_rows": len(mpc), "mpc_solve_count": sum(v[0] for v in mpc),
            "mpc_failed_solve_count": sum(v[1] for v in mpc), "physics_ground_non_success": nonzero_ground,
            "actor_final_tick_us": k[0], "actor_final_EGO_xyz_wxyz": actor[k],
            "initial_observation": {k:v for k,v in run["first"].items() if k != "elapsed_s"}}


def compare(a, b):
    p = {name: vector_difference(a["poses"][name], b["poses"][name], True) for name in POSES}
    d = {name: vector_difference(a["dynamic"][name], b["dynamic"][name], False) for name in DYNAMICS}
    image = image_difference(a,b)
    trace = {}
    for i, (x,y) in enumerate(zip(a["trace"],b["trace"])):
        fields = {k:[x.get(k),y.get(k)] for k in sorted(x.keys()|y.keys()) if x.get(k)!=y.get(k)}
        if fields:
            trace[i] = {"simulator_query_us": [a["query"][i],b["query"][i]], "fields": fields}
    pd = {kind: values_first(dict(enumerate(a["semantic"].get(kind,[]))), dict(enumerate(b["semantic"].get(kind,[]))))
          for kind in sorted(a["semantic"].keys()|b["semantic"].keys())}
    events = {kind: values_first(a["events"].get(kind,{}),b["events"].get(kind,{}))
              for kind in sorted(a["events"].keys()|b["events"].keys())}
    origin = a["metadata"]["render_start_us"]
    substantive = any(part["differing_rows"] or part["only_left"] or part["only_right"]
                      for part in (*p.values(),*d.values())) or bool(trace) or bool(
                      image["first_decoded_pixel_difference"] or image["only_left"] or image["only_right"]) or any(
                      x["mismatched"] for x in events.values())
    return {"pose_fields": p, "dynamic_fields": d, "camera": image, "event_fields": events,
            "first_camera_difference_used_by_frozen_policy": first_used_camera_difference(a,b),
            "trace": {"rows": [len(a["trace"]),len(b["trace"])], "mismatched_rows": len(trace),
                      "first": ({"decision": min(trace),**trace[min(trace)]} if trace else None)},
            "non_equal_normalized_ASL_streams": {k:v for k,v in pd.items() if v["mismatched"]},
            "identical_normalized_protobuf_or_run_record": not any(v["mismatched"] for v in pd.values()) and not trace,
            "substantive_numerical_or_event_change": substantive, "left_render_origin_us": origin}


def archive_arrays(path, data):
    compact={}
    camera = sorted(data["images"])
    compact["camera_times_end_start_us"] = np.asarray([key[:2] for key in camera], dtype=np.int64)
    compact["camera_payload_sha256"] = np.asarray([packet_hash(data["images"][key]) for key in camera], dtype="U64")
    for k in (*REPEATED_POSES,"ego_actor_pose"):
        vals = data["poses"][k]
        ids = sorted(vals)
        compact[k+"_time_us"] = np.asarray(ids,dtype=np.int64)
        compact[k+"_x_y_z_qw_qx_qy_qz"] = np.asarray([vals[j] for j in ids], dtype=np.float64)
    for k in DYNAMICS:
        vals = data["dynamic"][k]
        ids = sorted(vals)
        compact[k+"_key"] = np.asarray(ids,dtype=np.int64)
        compact[k+"_values"] = np.asarray([vals[j] for j in ids], dtype=np.float64)
    np.savez_compressed(path, **compact)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--without-repeat",action="store_true")
    ap.add_argument("--repeat-root",type=Path,default=REPEAT)
    args=ap.parse_args()
    out=task_path(args.output)
    if not out.name.startswith("alpasim-parallel-numeric") or out.exists():
        raise ValueError("Use a new alpasim-parallel-numeric* output")
    started=monotonic()
    panel, frozen = load_panel(REAL)
    approved = read(REAL / "complete.json")
    if approved["status"] != "REJECT_CONCURRENCY_REPLAY_DIFFERENCE":
        raise ValueError("This diagnostic binds the original failed exact gate")
    ars = case_receipts(REFERENCE, frozen)
    modes = {"archive_DLC_serial": ars}
    provenance = {"original_DSW_gate_sha256": digest(REAL/"complete.json")}
    configs = {}
    for source,name in ((REAL/"serial","DSW_serial_A"), (REAL/"parallel","DSW_parallel")):
        modes[name], configs[name] = collect_phase(source, frozen, panel)
    if not args.without_repeat:
        repeat=task_path(args.repeat_root)
        if not repeat.name.startswith("alpasim-parallel-dsw-repeat"):
            raise ValueError("Expected a dedicated serial repeat output")
        evidence=read(repeat / "launch-repeat.json")
        if (evidence["reference_gate_sha256"]!=digest(REAL/"complete.json")
                or evidence["panel_sha256"]!=digest(REAL/"panel.json")):
            raise ValueError("Different serial retry inputs")
        modes["DSW_serial_B"], configs["DSW_serial_B"] = collect_phase(repeat/"serial", frozen, panel)
        provenance["repeat_launch_sha256"] = digest(repeat/"launch-repeat.json")
        provenance["repeat_performance_sha256"] = digest(repeat/"serial/performance.json")
    if any(cfg != configs["DSW_serial_A"] for cfg in configs.values()):
        raise ValueError("Compared DSW runs do not replay the same per-scene simulator and policy config")
    comparisons = [("DSW_serial_A","DSW_parallel"),("archive_DLC_serial","DSW_serial_A"),
                   ("archive_DLC_serial","DSW_parallel")]
    if "DSW_serial_B" in modes:
        comparisons += [("DSW_serial_A","DSW_serial_B"),("DSW_serial_B","DSW_parallel"),
                        ("archive_DLC_serial","DSW_serial_B")]
    clips=[z["clip_id"] for z in panel["cases"]]
    result={}
    with TemporaryDirectory(prefix=".alpasim-parallel-numeric-", dir=out.parent) as temp:
        target=Path(temp)/out.name
        target.mkdir()
        for clip in clips:
            result[clip]={}
            for arm in ARMS:
                key=clip,arm
                records={}
                for mode, index in modes.items():
                    receipt,home,receipt_path=index[key]
                    d=extract(receipt,home)
                    artifact=target/f"{clip}.{arm}.{mode}.npz"
                    archive_arrays(artifact,d)
                    d["source"].update(rollout_receipt_sha256=digest(receipt_path),
                                       physical_arrays=artifact.name,physical_arrays_sha256=digest(artifact))
                    records[mode]=d
                result[clip][arm]={"sources":{m:d["source"] for m,d in records.items()},
                                   "cuts":{m:d["metadata"] for m,d in records.items()},
                                   "events_and_finals":{m:event_summary(d) for m,d in records.items()},
                                   "comparisons":{f"{a}__{b}":compare(records[a],records[b]) for a,b in comparisons}}
        write(target/"complete.json",{"status":"SCORE_BLIND_ALL_SOURCE_REPLAY_COMPARISON",
              "records":result,"modes":list(modes),"formal_score_or_evaluator_values_opened":False,
              "provenance": provenance,
              "numeric_source_sha256":digest(Path(__file__)),
              "coordinate_order":"ASL position vec xyz in its named frame and quaternion wxyz; dynamic vectors in rig",
              "event_scope":"ASL stop flag, navigation, ground-correction status and MPC; no collision/off-road evaluator values",
              "physical_equivalence_tolerances_used":False,"formal_concurrency_accepted":False,
              "duration_seconds_cpu_and_io":monotonic()-started})
        target.rename(out)


if __name__=="__main__":
    main()
