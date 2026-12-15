"""Compare the fixed single-PPU S0 trios under isolated simultaneous lanes."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
from threading import Event, Thread
from time import monotonic, sleep, time

import numpy as np

import navsafe_team_final as formal


ANCHORS = formal.GATE
BASE = formal.ROOT / "runs"
REFERENCE = BASE / "formal-s0-v1"
DSW = BASE / "engineering-concurrency-dsw-v1"
TRACE_KEYS = ("rgb_shape", "rgb_sha256", "history_sha256", "status_sha256")
TERMINAL_KEYS = ("state", "termination", "score", "success", "frames", "reason")
NATIVE_JSON = ("plan_records.json", "metrics.json", "navsafe_metrics.json",
               "inserted_actor_visibility.json", "event_outcome.json")
NATIVE_BYTES = ("trajectory.npy", "vehicle_states.npy", "ppu_first_frame.png")


def time_stamp():
    return datetime.now(timezone.utc).isoformat()


def phase_paths(path):
    return {token: path / token for token in ANCHORS}


def normalized(value, path, *, event=False):
    if isinstance(value, dict):
        return {k: normalized(v, path) for k, v in value.items() if not event or k not in ("elapsed_s", "cache")}
    if isinstance(value, list):
        return [normalized(v, path) for v in value]
    if isinstance(value, str) and value.startswith(str(path)):
        return "<episode>" + value.removeprefix(str(path))
    return value


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def compare_files(a, b, row, arm):
    pa, pb = (formal.verified_episode(p, row, arm) for p in (a, b))
    traces = [jsonl(p / "policy_inputs.jsonl") for p in (a, b)]
    left, right = ({item["frame"]: item for item in items} for items in traces)
    common = sorted(left.keys() & right.keys())
    different_inputs = [{"frame": i, "fields": [k for k in TRACE_KEYS if left[i][k] != right[i][k]]}
                        for i in common if any(left[i][k] != right[i][k] for k in TRACE_KEYS)]
    differences = [i for i in common if left[i]["plan_sha256"] != right[i]["plan_sha256"]]
    max_delta = max((float(np.abs(np.array(left[i]["trajectory_ego_f32"], dtype=np.float64)
                                  - np.array(right[i]["trajectory_ego_f32"], dtype=np.float64)).max())
                     for i in common), default=None)
    json_parity = {}
    for name in NATIVE_JSON:
        x, y = a / name, b / name
        json_parity[name] = ((not x.exists() and not y.exists()) or
                             (x.is_file() and y.is_file() and normalized(formal.read(x), a, event=name == "event_outcome.json")
                              == normalized(formal.read(y), b, event=name == "event_outcome.json")))
    bytes_parity = {}
    for name in NATIVE_BYTES + ("inserted_actor_trace.jsonl",):
        x, y = a / name, b / name
        optional = name.startswith("inserted_")
        bytes_parity[name] = ((optional and not x.exists() and not y.exists()) or
                              (x.is_file() and y.is_file() and formal.sha(x) == formal.sha(y)))
    terminal = {k: pa.get(k) == pb.get(k) for k in TERMINAL_KEYS}
    return dict(reference=str(a), replay=str(b), trace_counts=[len(left), len(right)],
                common_frames=common, missing_frames=sorted(left.keys() - right.keys()),
                extra_frames=sorted(right.keys() - left.keys()), changed_policy_inputs=different_inputs,
                changed_original_plan_frames=differences, max_abs_original_plan_difference=max_delta,
                all_trace_rows_exact=traces[0] == traces[1], physical_and_event_json_exact=json_parity,
                physical_arrays_png_and_actor_trace_byte_exact=bytes_parity, terminal_exact=terminal,
                accepted_artifact_sha256={"reference":pa["file_sha256"],"replay":pb["file_sha256"]},
                exact=traces[0] == traces[1] and all(json_parity.values()) and all(bytes_parity.values())
                      and all(terminal.values()))


def prior_attempt(row, arm, freeze_sha):
    folder = REFERENCE / "episodes" / row["token"] / arm
    proof = formal.read(folder / "accepted.json")
    path = Path(proof["attempt"])
    formal.recorded_operation(path, row, arm, freeze_sha)
    if path.parent != folder or formal.verified_episode(path, row, arm) != proof:
        raise ValueError("Accepted single-channel reference changed")
    return path


def sampling(path, stop):
    with path.open("x") as handle:
        while not stop.is_set():
            handle.write(f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')}\n")
            result = subprocess.run(["ppu-smi"], check=True, capture_output=True, text=True)
            handle.write(result.stdout)
            for field in Path("/proc/meminfo").read_text().splitlines():
                if field.split(":")[0] in ("MemFree", "MemAvailable"):
                    handle.write(field + "\n")
            handle.flush()
            stop.wait(2)


def arm_env(cache, arm):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", NAVSAFE_TEAM_FAST_PREFIX="1", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NAVSAFE_WORKER_RUNTIME=str(cache))
    for key in ("NAVSAFE_TEAM_CALLBACK", "NAVSAFE_TEAM_CALLBACK_PYTHON", "NAVSAFE_TEAM_CALLBACK_LD_LIBRARY_PATH",
                "C4_NAVSAFE_ARM", "C4_NAVSAFE_TRACE", "NAVSAFE_TEAM_LANE_CACHE", "NAVSAFE_TEAM_PYHOME"):
        env.pop(key, None)
    if arm != "il-base":
        env.update(C4_NAVSAFE_ARM=arm, NAVSAFE_TEAM_CALLBACK=str(formal.TASK / "src/navsafe_candidate_policy.py"))
    return env


def single_run(token, arm, directory, cache, cpus, timeout):
    done = directory / arm
    env = arm_env(cache, arm)
    policy = "il-base" if arm == "il-base" else "callback"
    start = time()
    with (directory / f"{arm}-launcher.log").open("x") as log:
        proc = subprocess.run(["taskset", "-c", cpus, "bash", str(formal.RUN), token, str(done), "--policy", policy,
                               "--timeout-s", str(timeout)], env=env, cwd=formal.TASK, stdout=log,
                              stderr=subprocess.STDOUT, check=False)
    end = time()
    with (directory / "timing.tsv").open("a") as handle:
        handle.write(f"{arm}\t{start:.9f}\t{end:.9f}\t{proc.returncode}\t{cpus}\n")
    print(f"serial {token} {arm} exit={proc.returncode} wall={end-start:.2f}s", flush=True)
    if proc.returncode:
        raise RuntimeError(f"Serial engineering attempt failed and remains preserved: {done}")


def dsw_serial(args):
    if args.wait_for_concurrent:
        end = monotonic() + args.wait_for_concurrent
        while not (DSW / "concurrent" / "finish.txt").exists():
            if monotonic() >= end:
                raise TimeoutError("Concurrent DSW phase has not finished")
            sleep(4)
    phase = DSW / "serial"
    phase.mkdir(exist_ok=False)
    (phase / "start.txt").write_text(f"started_utc={time_stamp()}\n")
    stop = Event()
    thread = Thread(target=sampling, args=(phase / "resources.log", stop))
    thread.start()
    cpus = ",".join(map(str, sorted(os.sched_getaffinity(0))))
    try:
        for token, folder in phase_paths(phase).items():
            folder.mkdir()
            for arm in formal.ARMS:
                single_run(token, arm, folder, DSW / "cache" / "serial" / "lane-0", cpus, args.timeout_s)
    finally:
        stop.set()
        thread.join()
    (phase / "finish.txt").write_text(time_stamp() + "\n")


def phase_timing(path):
    begins, ends, arms, input_hashes = [], [], {}, {}
    for token, folder in phase_paths(path).items():
        file = folder / "timing.tsv"
        arms[token] = {}
        if file.exists():
            input_hashes[f"{token}/timing.tsv"] = formal.sha(file)
            for line in file.read_text().splitlines():
                arm, started, ended, code, cpus = line.split("\t")
                start, end = float(started), float(ended)
                begins.append(start)
                ends.append(end)
                status = folder/arm/"attempt_status.json"
                arms[token][arm] = {"started_epoch_s":start,"finished_epoch_s":end,
                                    "wall_s":end-start,"exit":int(code),"cpus":cpus,
                                    "native_run_seconds":formal.read(status).get("elapsed_s") if status.is_file() else None}
    resources = path / "resources.log"
    resource_text = resources.read_text() if resources.exists() else ""
    if resources.exists():
        input_hashes[resources.name] = formal.sha(resources)
    hbm = re.findall(r"(\d+)MiB\s*/\s*(\d+)MiB\s+\|\s+(\d+)%", resource_text)
    ram = list(map(int, re.findall(r"MemAvailable:\s+(\d+)\s+kB", resource_text)))
    process_counts = [len(re.findall(r"^\|\s+0\s+\S+\s+\S+\s+\d+\s+[CG]+\s.*\d+MiB", sample, re.M))
                      for sample in re.split(r"(?m)^\d{4}-\d\d-\d\dT.*Z$", resource_text) if sample]
    overlap = None
    if all(set(arms[token]) == set(formal.ARMS) for token in ANCHORS):
        a, b = [list(arms[t].values()) for t in ANCHORS]
        overlap = sum(max(0, min(x["finished_epoch_s"], y["finished_epoch_s"])
                          - max(x["started_epoch_s"], y["started_epoch_s"])) for x in a for y in b)
    return dict(arms=arms, wall_s=max(ends)-min(begins) if begins else None, simultaneous_wall_s=overlap,
                ppu_peak_used_mib=max((int(x[0]) for x in hbm),default=None),
                ppu_total_mib=max((int(x[1]) for x in hbm),default=None),
                peak_sampled_ppu_util_pct=max((int(x[2]) for x in hbm),default=None),
                ppu_peak_sampled_processes=max(process_counts,default=None),
                ppu_samples=len(hbm), min_host_available_kib=min(ram,default=None),
                host_available_drop_kib=max(0, ram[0]-min(ram)) if ram else None,
                raw_timing_and_resource_sha256=input_hashes)


def dsw_compare(args):
    frozen, digest = formal.verify_freeze(REFERENCE,check_files=True)
    rows = {r["token"]:r for r in frozen["episodes"]}
    results = []
    caches_exact = []
    for lane, token in enumerate(ANCHORS):
        row = rows[token]
        for arm in formal.ARMS:
            baseline = prior_attempt(row, arm, digest)
            serial, concurrent = (DSW / phase / token / arm for phase in ("serial", "concurrent"))
            for phase, path, slot in (("serial", serial, 0), ("concurrent", concurrent, lane)):
                status = path/"attempt_status.json"
                if status.is_file():
                    caches_exact.append(formal.read(status)["cache"]==str(DSW/"cache"/phase/f"lane-{slot}"))
            comparisons = {}
            for label, a, b in (("concurrent_vs_dlc_single", baseline, concurrent),
                                ("dsw_serial_vs_dlc_single", baseline, serial),
                                ("concurrent_vs_dsw_serial", serial, concurrent)):
                if all((p / "attempt_status.json").exists() and formal.read(p / "attempt_status.json")["state"]
                       in formal.FINISHED for p in (a,b)):
                    comparisons[label] = compare_files(a, b, row, arm)
            results.append(dict(token=token,arm=arm,comparisons=comparisons))
    phases = {phase:phase_timing(DSW / phase) for phase in ("serial","concurrent")}
    complete = all(len(r["comparisons"])==3 for r in results) and all((DSW/p/"finish.txt").exists() for p in phases)
    exact = complete and len(caches_exact)==12 and all(caches_exact) and all(c["exact"] for r in results for c in r["comparisons"].values())
    ratio = phases["serial"]["wall_s"]/phases["concurrent"]["wall_s"] if complete else None
    speed = complete and ratio>=1.15
    new = dict(status="PASS_DSW_CONCURRENCY_2" if exact and speed else ("FAILED_DSW_CONCURRENCY_2" if complete else "IN_PROGRESS"),
               freeze_sha256=digest, source_sha256=formal.sha(Path(__file__)), reference=str(REFERENCE),
               phases=phases, comparisons=results, sufficient_speed=speed, all_replays_exact=exact,
               exact_isolated_cache_provenance=sum(caches_exact),
               serial_divided_by_concurrent_wall_speedup=ratio, throughput_threshold=1.15,
               strategy_quality_aggregation_used=False, utc=time_stamp())
    if complete:
        formal.put(DSW / "complete.json",new)
    else:
        formal.atomic(DSW / "progress.json",new)
    print(json.dumps({k:v for k,v in new.items() if k not in ("comparisons","phases")}),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    serial = sub.add_parser("serial")
    serial.add_argument("--wait-for-concurrent",type=int,default=0)
    serial.add_argument("--timeout-s",type=int,default=3600)
    sub.add_parser("compare")
    args = parser.parse_args()
    (dsw_serial if args.mode=="serial" else dsw_compare)(args)
