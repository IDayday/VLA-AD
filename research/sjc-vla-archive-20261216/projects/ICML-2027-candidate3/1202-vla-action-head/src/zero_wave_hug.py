"""Execute contiguous waves of the original, frozen HUGSIM rank assignment."""

import argparse
import errno
import fcntl
import os
from pathlib import Path
import re
import signal
import socket
from statistics import mean, median
import subprocess
import sys
from time import monotonic, sleep

import zero_hug_protocol as protocol
import zero_hug_run as original


WORLD = 16
NODE = "dlcapsaa397jh5ti-master-0"
TRANSIENT = {errno.ESTALE, errno.EIO, errno.EAGAIN, errno.ETIMEDOUT}


def acceptance_identity(path):
    # The original writer sorts keys. The terminal identity fields are at the end,
    # after its aggregate. The scheduler never opens the score section.
    with path.open("rb") as source:
        source.seek(-min(path.stat().st_size, 400), os.SEEK_END)
        tail = source.read()
    status = re.search(rb'^  "status": "([A-Z_]+)"', tail, re.M)
    scope = re.search(rb'^  "scope": "([a-z]+)"', tail, re.M)
    checksum = re.search(rb'^  "plan_sha256": "([0-9a-f]{64})"', tail, re.M)
    pairs = re.search(rb'^  "pairs": ([0-9]+)', tail, re.M)
    if not all((status, scope, checksum, pairs)):
        raise ValueError(f"Missing original terminal receipt identity at {path}")
    return status[1].decode(), scope[1].decode(), checksum[1].decode(), int(pairs[1])


def pair_identity(output, case, index, device, plan_sha, world):
    path = original.pair_root(output, case) / "PAIR.json"
    row = protocol.read(path)
    expected = ("COMPLETE_SAME_DEVICE_HUGSIM_PAIR", index, case, device, plan_sha, list(original.policy_order(index, world)))
    reported = tuple(row[key] for key in ("status", "index", "case", "device", "plan_sha256", "execution_order"))
    if reported != expected or set(row["episodes"]) != set(original.POLICIES):
        raise ValueError(f"Unexpected existing original pair identity at {path}")
    for ref in row["episodes"].values():
        dest = (path.parent / ref["path"]).resolve()
        if not dest.is_relative_to(path.parent) or not dest.is_file() or not re.fullmatch(r"[0-9a-f]{64}", ref["sha256"]):
            raise ValueError(f"Pair arm receipt absent or outside {path.parent}")
    return row["wall_seconds"]


def probe_gate(root, scope, world):
    run = protocol.read(root / "RUN.json")
    plan_file = protocol.assert_file({"path": run["plan_path"], "sha256": run["plan_sha256"]})
    plan = protocol.read(plan_file)
    sha = run["plan_sha256"]
    if plan["scope"] != scope or run["world"] != world or len(run["device_slots"]) != world:
        raise ValueError("Genuine original HUGSIM gate required")
    expected = ("PASS_HUGSIM_ENGINEERING_GATE", scope, sha, world)
    if acceptance_identity(root / "ACCEPTANCE.json") != expected:
        raise ValueError("Original HUGSIM verify has not accepted this gate")
    timing = protocol.read(root / "TIMING.json")
    if timing["exit_codes"] != [[rank, 0] for rank in range(world)]:
        raise ValueError("Incomplete gate worker exits")
    devices, durations = [], []
    for rank in range(world):
        private = root / f"rank-{rank:02d}"
        device = protocol.read(private / "DEVICE.json")
        if protocol.read(private / "RANK.json") != {"rank": rank, "indices": [rank], "plan_sha256": sha}:
            raise ValueError("Wrong gate rank or original index")
        if (device["world"], device["plan_sha256"], device["device"]["rank"], device["device"]["assigned_slot"]) != (
                world, sha, rank, run["device_slots"][rank]):
            raise ValueError("Changed gate hardware assignment")
        devices.append(device)
        # Repeated identity checks exercise the resume path with no simulator call.
        args = (root, plan["cases"][rank], rank, device["device"], sha, world)
        duration = pair_identity(*args)
        if pair_identity(*args) != duration:
            raise ValueError("Gate receipt changed across idempotence checks")
        durations.append(duration)
    if len({entry["device"]["accelerator_identity"] for entry in devices}) != world:
        raise ValueError("Duplicate accelerator identities in gate")
    return run, plan, devices, {"pairs": world, "wall_seconds": timing["wall_seconds"], "mean_pair_seconds": mean(durations),
                                "median_pair_seconds": median(durations), "slowest_pair_seconds": max(durations)}


def schedule(plan_path, gate_root, pairs_per_rank):
    full = protocol.read(plan_path)
    gate_run, gate, devices, timing = probe_gate(gate_root, "gate", WORLD)
    if gate_run["mode"] != "dlc" or gate_run["node"] != NODE:
        raise ValueError("HUGSIM gate was accepted on a different node")
    retained = full.keys() - {"scope", "cases"}
    if full["scope"] != "full" or retained != gate.keys() - {"scope", "cases"} or any(full[k] != gate[k] for k in retained):
        raise ValueError("Full plan changed model, data protocol or frozen original sources after gate")
    n = len(full["cases"])
    if n != 2180 or not 1 <= pairs_per_rank <= 24:
        raise ValueError("Expected the official 2,180-pair plan and a bounded rank window")
    lanes = {str(rank): list(range(rank, n, WORLD)) for rank in range(WORLD)}
    windows = []
    for start in range(0, max(map(len, lanes.values())), pairs_per_rank):
        indices = {rank: values[start:start + pairs_per_rank] for rank, values in lanes.items()}
        windows.append({"wave": len(windows) + 1, "pairs": sum(map(len, indices.values())), "ranks": indices})
    for rank, lane in lanes.items():
        if [i for wave in windows for i in wave["ranks"][rank]] != lane:
            raise ValueError("Waves must preserve the original complete rank assignment")
    return {"status": "FROZEN_HUGSIM_WAVES", "plan": protocol.fingerprint(plan_path), "gate_root": str(gate_root),
            "gate_plan_sha256": gate_run["plan_sha256"], "node": NODE, "world": WORLD, "slots": gate_run["device_slots"],
            "gate_timing": timing, "devices": devices, "pairs_per_rank": pairs_per_rank,
            "pairs": n, "waves": windows, "source": protocol.fingerprint(Path(__file__))}


def bound(path, expected_sha):
    if protocol.digest(path) != expected_sha:
        raise ValueError("Frozen HUGSIM wave roster digest changed")
    plan = protocol.read(path)
    protocol.assert_file(plan["source"])
    if plan != schedule(Path(plan["plan"]["path"]), Path(plan["gate_root"]), plan["pairs_per_rank"]):
        raise ValueError("Wave roster differs from original frozen coverage and gate")
    return plan


def wave_row(plan, wave):
    if not 1 <= wave <= len(plan["waves"]):
        raise ValueError("Unknown HUGSIM wave")
    return plan["waves"][wave - 1]


def wave_dir(output, wave):
    return output / "waves" / f"wave-{wave:02d}"


def rank_wave(args):
    import torch

    signal.signal(signal.SIGINT, original.stop)
    signal.signal(signal.SIGTERM, original.stop)
    config = protocol.read(args.schedule)
    row = wave_row(config, args.wave)
    if (torch.cuda.device_count() != 1 or protocol.digest(args.schedule) != args.schedule_sha or
            os.environ.get("CUDA_VISIBLE_DEVICES") != config["slots"][args.rank]):
        raise ValueError("Expected one accelerator with its original frozen rank assignment")
    torch.cuda.set_device(0)
    private = args.output / f"rank-{args.rank:02d}"
    path, sha = Path(config["plan"]["path"]), config["plan"]["sha256"]
    cases = protocol.read(path)["cases"]
    indices = row["ranks"][str(args.rank)]
    if not indices:
        return
    device = {"rank": args.rank, **original.gpu_identity(config["slots"][args.rank])}
    if device != config["devices"][args.rank]["device"]:
        raise ValueError("Physical accelerator identity changed since the accepted gate")
    simulator = original.configure_simulator(private / "simulator", args.output,
        any(cases[i]["load_HD_map"] for i in range(args.rank, len(cases), WORLD)))
    if any(simulator[key] != config["devices"][args.rank]["simulator"][key] for key in ("torch", "cuda_abi", "extensions")):
        raise ValueError("Actual HUGSIM simulator runtime differs from the admitted ABI")
    protocol.write(private / "DEVICE.json", {"device": device, "world": WORLD, "simulator": simulator, "plan_sha256": sha}, immutable=True)
    pending = [i for i in indices if not (original.pair_root(args.output, cases[i]) / "PAIR.json").is_file()]
    for i in indices:
        if i not in pending:
            pair_identity(args.output, cases[i], i, device, sha, WORLD)
    actor = original.Actor(path, private) if pending else None
    stage = wave_dir(args.output, args.wave) / f"rank-{args.rank:02d}"
    count = len(indices) - len(pending)
    start = monotonic()
    try:
        for index in pending:
            for attempt in range(3):
                try:
                    original.episode_pair(actor, cases[index], index, args.output, device, sha, WORLD)
                    break
                except OSError as error:
                    if error.errno not in TRANSIENT or attempt == 2:
                        raise
                    sleep(.25 * 2 ** attempt)
            pair_identity(args.output, cases[index], index, device, sha, WORLD)
            count += 1
            protocol.write(stage / "LIVE.json", {"rank": args.rank, "pairs": count, "expected": len(indices),
                                                    "elapsed_seconds": monotonic() - start})
    finally:
        if actor is not None:
            actor.close()


def complete_wave(output, config, schedule_sha, wave):
    row = wave_row(config, wave)
    cases = protocol.read(Path(config["plan"]["path"]))["cases"]
    plan_sha = config["plan"]["sha256"]
    for rank, indices in row["ranks"].items():
        for index in indices:
            pair_identity(output, cases[index], index, config["devices"][int(rank)]["device"], plan_sha, WORLD)
    return {"status": "PASS_HUGSIM_WAVE_COVERAGE", "schedule_sha256": schedule_sha, "plan_sha256": plan_sha,
            "wave": wave, "pairs": row["pairs"], "world": WORLD}


def wave_complete(output, config, schedule_sha, wave):
    result = protocol.read(wave_dir(output, wave) / "COMPLETE.json")
    row = wave_row(config, wave)
    if result != {"status": "PASS_HUGSIM_WAVE_COVERAGE", "schedule_sha256": schedule_sha, "plan_sha256": config["plan"]["sha256"],
                  "wave": wave, "pairs": row["pairs"], "world": WORLD}:
        raise ValueError("Different or incomplete HUGSIM wave receipt")


def launch(args, config):
    slots = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if slots != config["slots"] or socket.gethostname() != config["node"]:
        raise ValueError("Use the same approved HUGSIM node, slots and ranks as the successful gate")
    path = protocol.assert_file(config["plan"])
    original.validate_plan(protocol.read(path), WORLD)
    row = wave_row(config, args.wave)
    args.output.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGINT, original.stop)
    signal.signal(signal.SIGTERM, original.stop)
    with (args.output / ".wave.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol.write(args.output / "RUN.json", {"plan_path": str(path), "plan_sha256": config["plan"]["sha256"],
            "mode": "dlc", "node": config["node"], "device_slots": slots, "world": WORLD}, immutable=True)
        for wave in range(1, args.wave):
            wave_complete(args.output, config, args.schedule_sha, wave)
        stage = wave_dir(args.output, args.wave)
        stage.mkdir(parents=True, exist_ok=True)
        end = stage / "COMPLETE.json"
        receipt = lambda: complete_wave(args.output, config, args.schedule_sha, args.wave)
        if end.is_file():
            wave_complete(args.output, config, args.schedule_sha, args.wave)
            receipt()
            print(f"HUGSIM wave {args.wave} already accepted", flush=True)
            return
        start = monotonic()
        processes = []
        try:
            for rank, slot in enumerate(slots):
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": slot}
                with (stage / f"rank-{rank:02d}.log").open("a") as log:
                    command = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "worker", "--schedule", str(args.schedule),
                               "--schedule-sha", args.schedule_sha, "--output", str(args.output), "--wave", str(args.wave), "--rank", str(rank)]
                    processes.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
            last_count = None
            while any(process.poll() is None for process in processes):
                try:
                    count = sum(protocol.read(live)["pairs"] for live in stage.glob("rank-*/LIVE.json"))
                except OSError as error:
                    if error.errno not in TRANSIENT:
                        raise
                else:
                    if count != last_count:
                        print(f"HUGSIM wave {args.wave}: {count}/{row['pairs']} pairs, {monotonic() - start:.1f}s", flush=True)
                        last_count = count
                sleep(5)
            codes = [p.wait() for p in processes]
        finally:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
            for process in processes:
                process.wait()
        if any(codes):
            raise RuntimeError(f"Original HUGSIM rank failed: {codes}")
        protocol.write(end, receipt(), immutable=True)
        protocol.write(stage / "TIMING.json", {"wave": args.wave, "pairs": row["pairs"], "wall_seconds": monotonic() - start})
        print(f"PASS HUGSIM wave {args.wave}: {row['pairs']} original pairs", flush=True)


def verify(args, config):
    plan, sha = protocol.assert_file(config["plan"]), config["plan"]["sha256"]
    with (args.output / ".wave.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for row in config["waves"]:
            wave_complete(args.output, config, args.schedule_sha, row["wave"])
        for rank in range(WORLD):
            protocol.write(args.output / f"rank-{rank:02d}" / "RANK.json", {"rank": rank,
                "indices": list(range(rank, config["pairs"], WORLD)), "plan_sha256": sha}, immutable=True)
        acceptance = args.output / "ACCEPTANCE.json"
        if not acceptance.exists():
            original.verify(plan, args.output, WORLD)
        if acceptance_identity(acceptance) != ("PASS_HUGSIM_PAIRED_COVERAGE", "full", sha, config["pairs"]):
            raise ValueError("Expected the original acceptance covering all HUGSIM pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prep = modes.add_parser("prepare")
    for key in ("plan", "gate", "schedule", "single"):
        prep.add_argument(f"--{key}", type=Path, required=key != "single")
    prep.add_argument("--pairs-per-rank", type=int, default=10)
    for name in ("run", "worker", "verify"):
        mode = modes.add_parser(name)
        mode.add_argument("--schedule", type=Path, required=True)
        mode.add_argument("--schedule-sha", required=True)
        mode.add_argument("--output", type=Path, required=True)
        if name != "verify":
            mode.add_argument("--wave", type=int, required=True)
        if name == "worker":
            mode.add_argument("--rank", type=int, required=True, choices=range(WORLD))
    args = parser.parse_args()
    os.umask(0o077)
    args.schedule = protocol.local(args.schedule)
    if args.mode == "prepare":
        plan = protocol.local(args.plan)
        result = schedule(plan, protocol.local(args.gate), args.pairs_per_rank)
        if args.single is not None:
            _, single, _, _ = probe_gate(protocol.local(args.single), "single", 1)
            if any(single[key] != value for key, value in protocol.read(plan).items() if key not in ("cases", "scope")):
                raise ValueError("Single smoke did not use the same frozen protocol and model")
        protocol.write(args.schedule, result, immutable=True)
        print(protocol.digest(args.schedule), flush=True)
    else:
        args.output = protocol.local(args.output)
        if args.mode == "worker":
            rank_wave(args)
        else:
            config = bound(args.schedule, args.schedule_sha)
            (launch if args.mode == "run" else verify)(args, config)
