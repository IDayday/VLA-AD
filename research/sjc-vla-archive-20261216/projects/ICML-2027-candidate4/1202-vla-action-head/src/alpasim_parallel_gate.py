"""Stage and check same-PPU AlpaSim concurrency with the frozen rank worker."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import hashlib
import io
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
from time import monotonic, sleep

from alpasim_audit import config_identity
from alpasim_contract import SEED, STEPS, TASK, digest, pinned_sources, read, task_path, write
from alpasim_parallel_trace import fingerprint, first_mismatch, requested_length
from alpasim_run import ARMS, check_node_runtime, prior_stack


REFERENCE = TASK / "runtime/alpasim-final875-shard00"
ENTRY = TASK / "src/alpasim_run.py"
MIN_FREE_MIB = 10 * 1024
MIN_IDLE_MIB = 4 * 1024
CPU_PER_STREAM = 3
SELECT = "c4-1202-alpasim-parallel-engineering-v1"
ALLOCATION = 16
PHASES = ("serial", "parallel")


def utc():
    return datetime.now(timezone.utc).isoformat()


def blind_order(row):
    clip = row["clip_id"]
    return hashlib.sha256(f"{SELECT}|{clip}".encode("ascii")).digest(), clip


def baseline_plan():
    path = REFERENCE / "plan.json"
    plan = read(path)
    launch = read(REFERENCE / "launch.json")
    if (plan["scope"] != {"shard": 0, "shards": 4, "smoke": False}
            or plan["steps"] != STEPS or plan["seed"] != SEED
            or (plan["profile"], plan["feature_width"], plan["policy_module"]) != ("sdk22", 1536, "continuous_policy")
            or plan["ranks"] != ALLOCATION or len(plan["cases"]) != 219
            or read(REFERENCE / "exit-status.json") != dict.fromkeys(map(str, range(ALLOCATION)), 0)
            or launch["plan_sha256"] != digest(path)):
        raise ValueError("The known completed frozen shard00 plan is required")
    return plan, launch["plan_sha256"]


def case_receipts(root, plan):
    rows = {}
    expected = set()
    for rank in range(plan["ranks"]):
        rank_root = root / f"rank-{rank:02}"
        if read(rank_root / "rank-status.json") != dict.fromkeys(ARMS, 0):
            raise ValueError(f"Nonzero status: {rank_root}")
        for case in plan["cases"][rank::plan["ranks"]]:
            clip, seed = case["clip_id"], case["seed"]
            for arm in ARMS:
                home = rank_root / arm
                receipt = home / "receipts" / f"{clip}--{seed}.json"
                r = read(receipt)
                if (r["clip_id"], r["seed"], r["model"], r["navigation"], r["success"]) != (clip, seed, arm, "recorded", True):
                    raise ValueError(f"Invalid receipt: {receipt}")
                k = (clip, arm)
                if k in rows or not 0 < r["seconds"] < 10000:
                    raise ValueError(f"Nonunique or invalid elapsed time: {receipt}")
                rows[k] = (r, home, receipt)
                expected.add(receipt)
    if expected != set(root.glob("rank-*/*/receipts/*.json")):
        raise ValueError(f"Unexpected receipt coverage: {root}")
    return rows


def prepare(cases_per_card, cards, root):
    plan, source_sha = baseline_plan()
    rows = case_receipts(REFERENCE, plan)
    # Selection uses IDs only and is frozen before looking at any rollout transcript.
    pick = sorted(plan["cases"], key=blind_order)[:cases_per_card * cards]
    files = {}
    for c in pick:
        clip = c["clip_id"]
        files[clip] = {}
        for arm in ARMS:
            r, _, receipt = rows[(clip, arm)]
            asl = Path(r["rollout_directory"]) / "rollout.asl"
            files[clip][arm] = {"receipt": str(receipt), "sha256": digest(receipt), "recorded_seconds": r["seconds"],
                                "timing_origin": requested_length(asl)}
    m = {"status": "sealed_blind_engineering_panel", "source_shard": str(REFERENCE), "source_plan_sha256": source_sha,
         "cases": pick, "cards": cards, "cases_per_card": cases_per_card, "seed": SEED, "steps": STEPS,
         "selection": "ascending SHA256(selection_domain + '|' + clip_id), then clip_id",
         "selection_domain": SELECT, "source_rollout_identities": files, "read_any_official_score": False}
    root.mkdir(parents=True, exist_ok=False)
    write(root / "panel.json", m)


def load_panel(root):
    panel = read(root / "panel.json")
    plan, source_sha = baseline_plan()
    if (panel["status"] != "sealed_blind_engineering_panel" or panel["source_plan_sha256"] != source_sha
            or panel["source_shard"] != str(REFERENCE) or panel["cards"] not in (1, 16)
            or panel["cases_per_card"] != 2 or (panel["seed"], panel["steps"]) != (SEED, STEPS)
            or panel["cases"] != sorted(plan["cases"], key=blind_order)[:panel["cards"]*2]):
        raise ValueError("The engineering panel has changed from its deterministic blind selection")
    return panel, plan


def archive(root, output):
    panel, plan = load_panel(root)
    rows = case_receipts(REFERENCE, plan)
    selected = panel["cases"][:2]
    details = {}
    for case in selected:
        clip = case["clip_id"]
        verification = {}
        for arm in ARMS:
            row, home, receipt = rows[(clip, arm)]
            if digest(receipt) != panel["source_rollout_identities"][clip][arm]["sha256"]:
                raise ValueError(f"Archived receipt changed: {receipt}")
            f, stats = fingerprint(row, home)
            if first_mismatch(f, f) or sum(f["counts"].values()) <= STEPS:
                raise ValueError("Replay fingerprint self-check failed")
            copy = {**f, "streams": {**f["streams"], "driver_return": list(f["streams"]["driver_return"])}}
            copy["streams"]["driver_return"][0] = "artificial-altered-action"
            if first_mismatch(f, copy) != {"field": "driver_return", "first_row": 0,
                    "baseline_count": len(f["streams"]["driver_return"]),
                    "parallel_count": len(f["streams"]["driver_return"])}:
                raise ValueError("A modified action was missed by the blind comparator")
            verification[arm] = {"config": f["setup"], "first_observation": f["first"],
                                 "counts": f["counts"], **stats}
        if verification["native"]["first_observation"] != verification["direct"]["first_observation"]:
            raise ValueError("Frozen arms did not match at the first observation")
        details[clip] = verification
    timing = {}
    for arm in ARMS:
        z = [row["seconds"] for (clip, label), (row, _, _) in rows.items() if label == arm]
        timing[arm] = {"cases": len(z), "mean_seconds": statistics.mean(z), "median_seconds": statistics.median(z),
                       "p10_seconds": statistics.quantiles(z, n=10)[0],
                       "p90_seconds": statistics.quantiles(z, n=10)[-1],
                       "max_seconds": max(z)}
    receipt = {"status": "archive_full_transcript_parser_verified", "selected": details, "timing": timing,
               "source_plan_sha256": panel["source_plan_sha256"], "panel_sha256": digest(root / "panel.json"),
               "archived_wall_seconds": (REFERENCE / "exit-status.json").stat().st_mtime - (REFERENCE / "launch.json").stat().st_mtime,
               "score_values_opened": False, "concurrency_actually_run": False,
               "code_sha256": {str(p.relative_to(TASK)): digest(p) for p in (
                   Path(__file__).resolve(), Path(__file__).with_name("alpasim_parallel_trace.py").resolve())}}
    if output.exists():
        raise FileExistsError(output)
    write(output, receipt)


def devices_for(cards):
    devices = [v.strip() for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")]
    if len(devices) != cards or len(set(devices)) != cards or not all(devices):
        raise ValueError("Use the actual assigned one-device or sixteen-device CUDA_VISIBLE_DEVICES mask")
    return devices


def sample_ppu(devices):
    command = ["ppu-smi", "--query-ppu=index,uuid,memory.used,memory.total,utilization.core",
               "--format=csv,noheader,nounits"]
    raw = subprocess.run(command, capture_output=True, text=True, timeout=8, check=True).stdout
    rows = list(csv.reader(io.StringIO(raw), skipinitialspace=True))
    out = {}
    for d in devices:
        matching = [r for r in rows if len(r) == 5 and (r[0].strip() == d or r[1].strip().startswith(d))]
        if len(matching) != 1:
            raise ValueError(f"PPU telemetry cannot bind allocation device {d} uniquely")
        index, uuid, used, capacity, utilization = (p.strip() for p in matching[0])
        out[d] = {"index": int(index), "uuid": uuid, "used_mib": int(used), "memory_mib": int(capacity),
                  "core_percent": float(utilization) if utilization not in ("N/A", "[N/A]") else None}
    if len({o["uuid"] for o in out.values()}) != len(devices):
        raise ValueError("Allocated devices did not map to unique physical PPUs")
    return out


def affinity(devices, parallel):
    cores = sorted(os.sched_getaffinity(0))
    required = len(devices) * CPU_PER_STREAM * 2
    if len(cores) < required + 1:
        raise ValueError(f"Need {required} worker CPU slots and one telemetry slot, available {len(cores)}")
    slots = [cores[j*2*CPU_PER_STREAM:(j+1)*2*CPU_PER_STREAM] for j in range(len(devices))]
    if not parallel:
        return slots, cores[required:]
    return [s[:CPU_PER_STREAM] for s in slots] + [s[CPU_PER_STREAM:] for s in slots], cores[required:]


def check_ports(base, ranks):
    if not 1024 <= base <= 65535 - ranks*16 or not (base+ranks*16 <= 23560 or base >= 24584):
        raise ValueError("Chosen lane ports overlap the four frozen shard port ranges")
    with ExitStack() as stack:
        for lane in range(ranks):
            for offset in (0, 5, 6, 7, 8):
                sock = stack.enter_context(socket.socket())
                sock.bind(("127.0.0.1", base+lane*16+offset))


def terminate_groups(children):
    # Every group here was launched in its own session by this invocation.
    for process in children.values():
        if process.poll() is not None and process.returncode == 0:
            continue
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for process in children.values():
        if process.poll() is None:
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                pass
        if process.returncode == 0:
            continue
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def phase(out, frozen, panel, state, devices, port, timeout, phase_timeout, baseline):
    parallel = out.name == "parallel"
    assigned_cores, watchdog_cores = affinity(devices, parallel)
    ranks = len(assigned_cores)
    check_ports(port, ranks)
    out.mkdir(exist_ok=False)
    plan = {**frozen, "ranks": ranks, "cases": panel["cases"], "output": str(out)}
    scene_ids = [case["clip_id"] for case in panel["cases"]]
    for k in ("hoods", "scenes"):
        plan[k] = {clip: frozen[k][clip] for clip in scene_ids}
    write(out / "plan.json", plan)
    write(out / "launch.json", {"node": socket.gethostname(), "pool_task": os.environ.get("COMPUTE_POOL_TASK"),
                               "plan_only": False, "engineering_only": True, "plan_sha256": digest(out / "plan.json")})
    write(out / "runtime-abi.json", state)
    lanes = {r: {"physical_device_mask": devices[r % len(devices)], "cpus": cpu,
                 "port_base": port+16*r, "cases": plan["cases"][r::ranks]}
             for r, cpu in enumerate(assigned_cores)}
    write(out / "allocation.json", {"watchdog_cpu_slots": watchdog_cores, "lanes": lanes})
    children = {}
    start = monotonic()
    completed = 0
    peaks = {d: row["used_mib"] for d,row in baseline.items()}
    original_mask = os.sched_getaffinity(0)
    os.sched_setaffinity(0, watchdog_cores)
    try:
        for rank, lane in lanes.items():
            root = out / f"rank-{rank:02}"
            root.mkdir()
            worker_env = dict(os.environ, CUDA_VISIBLE_DEVICES=lane["physical_device_mask"])
            command = ["taskset", "-c", ",".join(map(str,lane["cpus"])), sys.executable, "-B", str(ENTRY),
                       "--output", str(out), "--rank", str(rank), "--port-base", str(port), "--timeout", str(timeout)]
            with (root / "supervisor.log").open("x") as log:
                children[rank] = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                                  env=worker_env, start_new_session=True)
        with (out / "ppu-samples.csv").open("x", buffering=1) as stream:
            monitor = csv.writer(stream)
            monitor.writerow(("elapsed_s", "allocation_device", "uuid", "used_mib", "capacity_mib", "core_percent"))
            while True:
                codes = {rank: child.poll() for rank, child in children.items()}
                failed = {rank: rc for rank, rc in codes.items() if rc not in (0, None)}
                if failed:
                    raise RuntimeError(f"Failed local rank(s) {failed}, inspect {out}")
                tick = monotonic()-start
                ppu = sample_ppu(devices)
                for d, row in ppu.items():
                    peaks[d] = max(peaks[d], row["used_mib"])
                    monitor.writerow((round(tick, 2), d, row["uuid"], row["used_mib"],
                                      row["memory_mib"], row["core_percent"]))
                    if row["memory_mib"] - row["used_mib"] < MIN_FREE_MIB:
                        raise RuntimeError(f"PPU {d} reserved HBM headroom crossed; {row}")
                n = len(list(out.glob("rank-*/*/receipts/*.json")))
                if n != completed:
                    completed = n
                    print(f"{out.name} {n}/{len(scene_ids)*len(ARMS)} rollout receipts", flush=True)
                if all(rc == 0 for rc in codes.values()):
                    break
                if tick > phase_timeout:
                    raise TimeoutError(f"{out.name} exceeded wall limit {phase_timeout}s")
                sleep(5)
    finally:
        terminate_groups(children)
        os.sched_setaffinity(0, original_mask)
        write(out / "exit-status.json", {str(i): child.returncode for i, child in children.items()})
    write(out / "performance.json", {"status": "all_registered_lanes_finished", "wall_seconds": monotonic()-start,
                                     "rollouts": completed, "peak_used_mib_by_device": peaks})
    return peaks


def gate_run(root, base, timeout, limit):
    panel, frozen = load_panel(root)
    if any((root / name).exists() for name in PHASES):
        raise FileExistsError("Use a fresh gate root after a previous attempt")
    devices = devices_for(panel["cards"])
    check_ports(base, panel["cards"])
    check_ports(base+256, 2*panel["cards"])
    initial = sample_ppu(devices)
    if any(row["used_mib"] > MIN_IDLE_MIB for row in initial.values()):
        raise RuntimeError("Allocated PPU has an incumbent device-memory consumer")
    if pinned_sources(frozen["policy_module"]) != frozen["source_sha256"] or digest(frozen["checkpoint"]) != frozen["checkpoint_sha256"]:
        raise ValueError("Frozen source or checkpoint changed")
    native, _ = prior_stack()
    state = check_node_runtime(native, frozen["profile"], frozen["policy_module"], frozen["feature_width"])
    write(root / "host.json", {"node": socket.gethostname(), "utc": utc(), "initial": initial,
         "panel_sha256": digest(root / "panel.json"), "profile": state, "environment": {
             key: os.environ.get(key) for key in ("CUDA_VISIBLE_DEVICES", "CUDA_HOME", "COMPUTE_POOL_TASK")}})
    peaks = phase(root / "serial", frozen, panel, state, devices, base, timeout, limit, initial)
    post = sample_ppu(devices)
    predicted = {d: row["used_mib"] + 2 * max(0, peaks[d]-initial[d]["used_mib"]) for d,row in post.items()}
    for d,row in post.items():
        if row["used_mib"] > MIN_IDLE_MIB or row["memory_mib"] - predicted[d] < MIN_FREE_MIB:
            raise RuntimeError(f"PPU {d} cannot conservatively fit two copies plus the 10 GiB reserve: "
                               f"reported total {row['memory_mib']} MiB, estimated {predicted[d]} MiB used")
    write(root / "hbm-preflight.json", {"observed_serial_peak_mib": peaks, "idle_after_serial": post,
                                      "two_stream_conservative_estimate_mib": predicted,
                                      "retained_headroom_mib": MIN_FREE_MIB})
    phase(root / "parallel", frozen, panel, state, devices, base+256, timeout, limit, post)


def collect_phase(root, frozen, panel):
    plan = read(root / "plan.json")
    launch = read(root / "launch.json")
    if (plan["cases"] != panel["cases"] or digest(root / "plan.json") != launch["plan_sha256"]
            or any(plan[k] != frozen[k] for k in ("checkpoint_sha256", "source_sha256", "profile", "scope", "seed", "steps"))
            or read(root / "exit-status.json") != dict.fromkeys(map(str, range(plan["ranks"])), 0)):
        raise ValueError(f"Unbound or incomplete gate phase: {root}")
    receipts = case_receipts(root, plan)
    configs = {}
    for (clip, arm), (_, home, _) in receipts.items():
        sim, scenes, hoods, controller, evaluation = config_identity(home)
        scene = [s for s in scenes if s["source"]["clip_id"] == clip]
        if len(scene) != 1 or sim["send_recording_ground_truth"] or sim["send_vectorized_observation"]:
            raise ValueError("Changed clip or privileged simulator input")
        configs[(clip, arm)] = (sim, scene, hoods[clip], controller, evaluation, digest(home / "driver-config.yaml"))
    return receipts, configs


def verify_allocation(root, panel, devices):
    data = {}
    for name in PHASES:
        lanes = read(root / name / "allocation.json")["lanes"]
        factor = 1 if name == "serial" else 2
        utilization = Counter(lane["physical_device_mask"] for lane in lanes.values())
        if utilization != dict.fromkeys(devices, factor):
            raise ValueError("Wrong logical-to-physical device assignment in gate")
        cpus, cases = defaultdict(set), {}
        for rank, lane in lanes.items():
            device = lane["physical_device_mask"]
            cpus[device].update(lane["cpus"])
            expected_cases = panel["cases"][int(rank)::len(lanes)]
            if lane["cases"] != expected_cases or len(lane["cpus"]) != 2*CPU_PER_STREAM//factor:
                raise ValueError("Unexpected case assignment or CPU sizing in gate")
            cases.update({item["clip_id"]:device for item in lane["cases"]})
        if len(set().union(*cpus.values())) != 2*CPU_PER_STREAM*len(devices):
            raise ValueError("Overlapping CPU affinity in gate")
        data[name] = (dict(cpus), cases)
    if data["serial"] != data["parallel"]:
        raise ValueError("A case or the physical CPU budget changed devices between modes")
    return data["serial"][1]


def actual_overlap(receipts, cases):
    interval = defaultdict(list)
    for (clip, arm), (row, _, path) in receipts.items():
        end = path.stat().st_mtime_ns / 1e9
        interval[cases[clip]].append((end-row["seconds"], end, clip, arm))
    return {d: {"sum_overlapping_different_clip_seconds": sum(
        max(0., min(a[1], b[1])-max(a[0], b[0]))
        for i, a in enumerate(items) for b in items[i+1:] if a[2] != b[2]),
        "sum_rollout_seconds": sum(a[1]-a[0] for a in items)} for d, items in interval.items()}


def compare(root):
    panel, frozen = load_panel(root)
    (serial, serial_cfg), (parallel, parallel_cfg) = (collect_phase(root / phase,frozen,panel) for phase in PHASES)
    if serial_cfg != parallel_cfg or serial.keys() != parallel.keys():
        raise ValueError("Frozen configs or ROI/coverage changed under concurrency")
    host = read(root / "host.json")
    if host["panel_sha256"] != digest(root / "panel.json"):
        raise ValueError("Unbound physical device receipt")
    perf = {name: read(root / name / "performance.json") for name in PHASES}
    devices = set(host["initial"])
    cases = verify_allocation(root, panel, devices)
    overlap = {"serial": actual_overlap(serial, cases), "parallel": actual_overlap(parallel, cases)}
    left_seen, right_seen = {}, {}
    replay = []
    mismatch_count = 0
    for key in sorted(serial):
        witnesses, provenance = [], []
        for collection, seen in ((serial,left_seen),(parallel,right_seen)):
            row, home, receipt = collection[key]
            f, about = fingerprint(row, home)
            seen[key] = f["first"]
            about["receipt_sha256"] = digest(receipt)
            witnesses.append(f)
            provenance.append(about)
        difference = first_mismatch(*witnesses)
        mismatch_count += bool(difference)
        clip, arm = key
        record = {"clip": clip, "arm": arm, "first_difference": difference,
                  "counts": [w["counts"] for w in witnesses], "serial": provenance[0], "parallel": provenance[1]}
        replay.append(record)
    two_first = {name: all(modes[(clip["clip_id"], ARMS[0])] == modes[(clip["clip_id"], ARMS[1])]
                          for clip in panel["cases"])
                 for name, modes in (("serial", left_seen), ("parallel", right_seen))}
    equal = mismatch_count == 0 and all(two_first.values())
    concurrent = all(x["sum_overlapping_different_clip_seconds"]>0 for x in overlap["parallel"].values())
    speed = perf["serial"]["wall_seconds"] / perf["parallel"]["wall_seconds"]
    output = root / "complete.json"
    if output.exists():
        raise FileExistsError(output)
    status = ("REJECT_CONCURRENCY_REPLAY_DIFFERENCE" if not equal else
              "IDENTICAL_FULL_TRANSCRIPTS" if concurrent else "INCONCLUSIVE_NO_ACTUAL_OVERLAP")
    write(output, {"status": status,
                   "clip_count": len(panel["cases"]), "per_phase_rollouts": len(serial), "mismatch_count": mismatch_count,
                   "both_arms_share_initial_observation": two_first, "panel_sha256": host["panel_sha256"],
                   "observed_wall_speedup": speed, "performance": perf, "records": replay,
                   "overlap_from_same_host_receipt_timestamps": overlap,
                   "official_score_values_opened": False, "formal_run_eligibility": False,
                   "note": "Same-device serial-first order; operating-system file cache is not cleared."})
    return int(not equal or not concurrent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    stage = commands.add_parser("prepare")
    stage.add_argument("--cards", type=int, choices=(1,16), default=1)
    ap = commands.add_parser("archive")
    ap.add_argument("--receipt", type=Path, required=True)
    run = commands.add_parser("run")
    run.add_argument("--port-base", type=int, default=30400)
    run.add_argument("--timeout", type=int, default=1800)
    run.add_argument("--phase-wall-limit", type=int, default=1800)
    review = commands.add_parser("compare")
    for command in (stage, ap, run, review):
        command.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = task_path(args.root)
    if not root.name.startswith("alpasim-parallel-"):
        parser.error("Use a separately named project-local alpasim-parallel-* directory")
    if args.action == "prepare":
        return prepare(2, args.cards, root)
    if args.action == "archive":
        receipt = task_path(args.receipt)
        if not receipt.name.startswith("alpasim-parallel-"):
            parser.error("Use a new alpasim-parallel-* archive receipt")
        return archive(root, receipt)
    if args.action == "compare":
        return compare(root)

    def stop(signum, _frame):
        raise KeyboardInterrupt(f"gate got signal {signum}")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    return gate_run(root, args.port_base, args.timeout, args.phase_wall_limit)


if __name__ == "__main__":
    raise SystemExit(main())
