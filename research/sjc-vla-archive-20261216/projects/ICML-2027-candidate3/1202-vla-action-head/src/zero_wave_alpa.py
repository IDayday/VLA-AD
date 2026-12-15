"""Resume full, frozen AlpaSim evaluation in contiguous per-rank clip waves."""

import argparse
import fcntl
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
from time import monotonic
from types import SimpleNamespace

import zero_alpa_protocol as protocol
import zero_alpa_run as original


WORLD = 16
SEEDS = protocol.SEEDS
ARMS = protocol.POLICIES
SOURCE_RECEIPT = protocol.TASK / "evidence/zero_alpa/resolved-version.json"
GATE_LAUNCHER = protocol.TASK / "src/alpa_source_env.sh"
GATE_SUBMISSION = protocol.TASK / "evidence/c3-1202-alpa-control-16gate-v1-submission.json"
CHECKOUT_COMMIT = "ffce3667841691c7fe2ca763c5c10e2949c8ca0e"
VERSION_SOURCES = ("nurec/config/version.py", "nurec/grpc/serve.py", "bazel/version/workspace_status.sh", "bazel/version/version_string.sh")


def keys(lanes):
    return {(policy, row["clip_id"], row["seed"]) for lane in lanes.values() for row in lane for policy in ARMS}


def fixed_layout(clips_per_rank):
    if not 1 <= clips_per_rank <= 8:
        raise ValueError("Expected a bounded whole-clip rank window")
    full = original.layout("full", WORLD)
    width = clips_per_rank * len(SEEDS)
    waves = []
    for start in range(0, max(map(len, full.values())), width):
        lanes = {rank: rows[start:start + width] for rank, rows in full.items()}
        waves.append({"wave": len(waves) + 1, "episodes": len(keys(lanes)), "lanes": lanes})
    for rank, rows in full.items():
        if [row for wave in waves for row in wave["lanes"][rank]] != rows:
            raise ValueError("Waves must retain the original clip/seed assignment")
        for start in range(0, len(rows), len(SEEDS)):
            clip = rows[start:start + len(SEEDS)]
            if len({r["clip_id"] for r in clip}) != 1 or tuple(r["seed"] for r in clip) != SEEDS:
                raise ValueError("Each wave must retain the complete clip's fixed noise schedule")
    if len(keys(full)) != 5250 or sum(row["episodes"] for row in waves) != 5250:
        raise ValueError("Wrong full AlpaSim population")
    return full, waves


def environment_contract():
    receipt = protocol.read(SOURCE_RECEIPT)
    if (receipt["status"], receipt["source_commit"], receipt["checked_files"], receipt["differing"],
            receipt["benchmark_outcome_examined"]) != ("PASS", CHECKOUT_COMMIT, 768, 0, False):
        raise ValueError("Expected the official NuRec 26.10 source resolution audit")
    return {"proof": protocol.fingerprint(SOURCE_RECEIPT), "gate_launcher": protocol.fingerprint(GATE_LAUNCHER),
            "source_commit": CHECKOUT_COMMIT,
            "env": {"BUILD_WORKSPACE_DIRECTORY": receipt["checkout"], "GIT_OPTIONAL_LOCKS": "0"}}


def check_source_environment(contract):
    if contract != environment_contract():
        raise ValueError("Changed official renderer version and source binding")
    env = {**os.environ, **contract["env"]}
    checkout = Path(env["BUILD_WORKSPACE_DIRECTORY"])
    profile = protocol.PROFILE / "public/nurec-26.10"
    head = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], check=True, capture_output=True, text=True, env=env).stdout.strip()
    if head != contract["source_commit"] or any(protocol.digest(checkout / p) != protocol.digest(profile / p) for p in VERSION_SOURCES):
        raise ValueError("Official renderer version-workspace source differs from the accepted 16-device gate")
    return contract["env"]


def validate_gate_launch(ready_path, submission_path, contract):
    task = protocol.read(submission_path)
    argv = task["argv"]
    declared_output = Path(argv[argv.index("--output") + 1])
    output = protocol.local(protocol.TASK / declared_output)
    source = "{workspace}/" + str(GATE_LAUNCHER.relative_to(Path("/mnt/workspace")))
    if ("src/alpa_source_env.sh" not in argv or ready_path.parent != output or
            task["code_files"].get(source) != contract["gate_launcher"]["sha256"] or task["resources"]["gpus"] != WORLD):
        raise ValueError("Gate must use the same hashed renderer environment launcher and 16-device output")


def gate_identity(path, plan):
    gate = protocol.read(path)
    gate_run = protocol.read(protocol.assert_file(gate["run"]))
    if (gate["status"], gate["scope"], gate["episodes"], gate_run["scope"], gate_run["node"], gate_run["plan"], gate["plan"]) != (
            "PASS_ALPASIM_ROLLOUT_COVERAGE", "gate", 32, "gate", protocol.NODE, plan, plan):
        raise ValueError("Original AlpaSim verifier must accept the same model and node on all 16 ranks")
    if gate_run["lanes"] != original.layout("gate", WORLD) or len(gate_run["devices"]) != WORLD or len(set(gate_run["devices"])) != WORLD:
        raise ValueError("AlpaSim gate used a different official rank layout or accelerator roster")
    collected = {(r["policy"], r["clip_id"], r["seed"]) for r in gate["evidence"]}
    if collected != keys(gate_run["lanes"]) or len(collected) != len(gate["evidence"]):
        raise ValueError("Incomplete official AlpaSim gate pair identities")
    return gate_run


def schedule(plan_path, gate_path, clips_per_rank, gate_submission):
    binding = protocol.fingerprint(plan_path)
    environment = environment_contract()
    validate_gate_launch(gate_path, gate_submission, environment)
    gate_run = gate_identity(gate_path, binding)
    lanes, waves = fixed_layout(clips_per_rank)
    run = {"scope": "full", "node": gate_run["node"], "devices": gate_run["devices"], "plan": binding,
           "port_base": gate_run["port_base"], "lanes": lanes}
    return {"status": "FROZEN_ALPASIM_WAVES", "source": protocol.fingerprint(Path(__file__)),
            "gate": protocol.fingerprint(gate_path), "clips_per_rank": clips_per_rank, "world": WORLD,
            "gate_submission": protocol.fingerprint(gate_submission), "environment_contract": environment,
            "episodes": 5250, "run": run, "waves": waves}


def bound(path, expected_sha):
    if protocol.digest(path) != expected_sha:
        raise ValueError("Frozen AlpaSim wave schedule digest changed")
    data = protocol.read(path)
    protocol.assert_file(data["source"])
    plan_path = protocol.assert_file(data["run"]["plan"])
    gate_path = protocol.assert_file(data["gate"])
    gate_submission = protocol.assert_file(data["gate_submission"])
    if data != schedule(plan_path, gate_path, data["clips_per_rank"], gate_submission):
        raise ValueError("AlpaSim waves no longer match the admitted simulator topology or old rank layout")
    return data


def wave_row(roster, wave):
    if not 1 <= wave <= len(roster["waves"]):
        raise ValueError("Unknown AlpaSim wave")
    return roster["waves"][wave - 1]


def wave_dir(output, wave):
    return output / "waves" / f"wave-{wave:02d}"


def dispatch_worker(output, rank, full_run, scoped_lanes, worker=original.worker):
    """Only the RUN read in the original worker receives the current lane window."""
    run_path = output / "RUN.json"
    read = original.read
    if read(run_path) != full_run:
        raise ValueError("Original full AlpaSim RUN receipt changed")

    def read_this_wave(path):
        return full_run | {"lanes": scoped_lanes} if Path(path) == run_path else read(path)

    try:
        original.read = read_this_wave
        worker(SimpleNamespace(output=output, rank=rank))
    finally:
        original.read = read


def rank_wave(args):
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if protocol.digest(args.schedule) != args.schedule_sha:
        raise ValueError("Changed frozen AlpaSim wave schedule")
    roster = protocol.read(args.schedule)
    run = roster["run"]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != run["devices"][args.rank] or socket.gethostname() != run["node"]:
        raise ValueError("Use the admitted accelerator ordinal, rank and node for this original worker")
    if any(os.environ.get(name) != value for name, value in roster["environment_contract"]["env"].items()):
        raise ValueError("Original worker did not inherit the admitted NuRec environment")
    row = wave_row(roster, args.wave)
    if row["lanes"][str(args.rank)]:
        dispatch_worker(args.output, args.rank, run, row["lanes"])


def stop(signum, _):
    raise SystemExit(128 + signum)


def wave_expected(roster, wave, schedule_sha):
    row = wave_row(roster, wave)
    return {"status": "PASS_ALPASIM_WAVE_COVERAGE", "wave": wave, "world": WORLD, "episodes": row["episodes"],
            "schedule_sha256": schedule_sha, "plan_sha256": roster["run"]["plan"]["sha256"]}


def accepted_wave(output, roster, wave, schedule_sha):
    expected = wave_expected(roster, wave, schedule_sha)
    if protocol.read(wave_dir(output, wave) / "COMPLETE.json") != expected:
        raise ValueError("Changed AlpaSim wave completion receipt")


def check_wave(output, roster, wave):
    row = wave_row(roster, wave)
    expected = keys(row["lanes"])
    actual = original.completed(output)
    if not expected.issubset(actual):
        raise ValueError(f"Only {len(expected & actual.keys())}/{len(expected)} original rollout identities completed in wave {wave}")
    original.expected_versions([actual[k] for k in expected])
    for rank, entries in row["lanes"].items():
        base = output / f"rank-{int(rank):02d}"
        for policy in ARMS:
            for entry in entries:
                path = Path(actual[(policy, entry["clip_id"], entry["seed"])]["rollout_directory"])
                if not path.is_relative_to(base / policy):
                    raise ValueError("AlpaSim rollout moved to a different original rank or policy")


def launch(args, roster):
    run = roster["run"]
    slots = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if slots != run["devices"] or socket.gethostname() != run["node"]:
        raise ValueError("Use the accepted 16-device allocation on the same approved DLC node")
    os.environ.update(check_source_environment(roster["environment_contract"]))
    protocol.check_plan(protocol.read(protocol.assert_file(run["plan"])))
    row = wave_row(roster, args.wave)
    args.output.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with (args.output / ".wave.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol.write(args.output / "RUN.json", run, immutable=True)
        for wave in range(1, args.wave):
            accepted_wave(args.output, roster, wave, args.schedule_sha)
        stage = wave_dir(args.output, args.wave)
        stage.mkdir(parents=True, exist_ok=True)
        receipt = stage / "COMPLETE.json"
        if receipt.exists():
            accepted_wave(args.output, roster, args.wave, args.schedule_sha)
            check_wave(args.output, roster, args.wave)
            print(f"AlpaSim wave {args.wave} already accepted", flush=True)
            return
        processes = []
        start = monotonic()
        try:
            for rank, slot in enumerate(slots):
                if not row["lanes"][str(rank)]:
                    continue
                private = args.output / f"rank-{rank:02d}" / "runtime"
                private.mkdir(parents=True, exist_ok=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=slot, PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
                           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false",
                           TMPDIR=str(private), XDG_CACHE_HOME=str(private), HF_HOME=str(private))
                with (stage / f"rank-{rank:02d}.log").open("a") as log:
                    command = [str(protocol.COMMON), "-B", str(Path(__file__).resolve()), "worker", "--output", str(args.output),
                               "--rank", str(rank), "--wave", str(args.wave), "--schedule", str(args.schedule), "--schedule-sha", args.schedule_sha]
                    processes.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
            status = [process.wait() for process in processes]
        finally:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
            for process in processes:
                process.wait()
        if any(status):
            raise RuntimeError(f"Original AlpaSim worker exits: {status}")
        check_wave(args.output, roster, args.wave)
        protocol.write(stage / "TIMING.json", {"episodes": row["episodes"], "wall_seconds": monotonic() - start})
        protocol.write(receipt, wave_expected(roster, args.wave, args.schedule_sha), immutable=True)
        print(f"PASS AlpaSim wave {args.wave}: {row['episodes']} original rollouts", flush=True)


def verify(args, roster):
    os.environ.update(check_source_environment(roster["environment_contract"]))
    with (args.output / ".wave.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for row in roster["waves"]:
            accepted_wave(args.output, roster, row["wave"], args.schedule_sha)
        if protocol.read(args.output / "RUN.json") != roster["run"]:
            raise ValueError("Full rank layout differs from the original AlpaSim verifier's input")
        final = args.output / "VERIFIED.json"
        if not final.exists():
            with (args.output / "private-verify.log").open("a") as log:
                subprocess.run([str(protocol.COMMON), "-B", str(protocol.TASK / "src/zero_alpa_run.py"), "verify",
                                "--output", str(args.output), "--score"], check=True, stdout=log, stderr=subprocess.STDOUT)
        with final.open("rb") as source:
            source.seek(-min(final.stat().st_size, 440), os.SEEK_END)
            tail = source.read()
        if (not re.search(rb'^  "status": "PASS_ALPASIM_ROLLOUT_COVERAGE"', tail, re.M) or
                not re.search(rb'^  "scope": "full"', tail, re.M)):
            raise ValueError("Original AlpaSim full-population receipt missing")
        expected = [args.output / "metrics" / policy / name / "dual-metrics.json"
                    for policy in ARMS for name in ["all-seeds", *map(str, SEEDS)]]
        if not all(path.is_file() for path in expected):
            raise ValueError("Original AlpaSim verification did not seal every official metric receipt")


def draft(args):
    lanes, waves = fixed_layout(args.clips_per_rank)
    old = protocol.read(args.reference_layout)
    if old != {"lanes": lanes, "episodes": 5250}:
        raise ValueError("New waves diverge from the existing original AlpaSim layout fixture")
    # Exercise the read-only worker adapter twice against a temporary original RUN.
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(prefix=".alpa-zero-wave-check-", dir=protocol.TASK / "cache") as stage:
        out = Path(stage)
        immutable = {"scope": "full", "lanes": lanes}
        source = out / "RUN.json"
        protocol.write(source, immutable, immutable=True)
        initial = source.read_bytes()
        for index in (0, -1):
            observed = waves[index]["lanes"]

            def probe(worker_args):
                if worker_args.rank != 0 or original.read(source)["lanes"] != observed:
                    raise ValueError("Worker did not receive the requested immutable rank window")

            dispatch_worker(out, 0, immutable, observed, probe)
            dispatch_worker(out, 0, immutable, observed, probe)
            if source.read_bytes() != initial:
                raise ValueError("Worker adapter modified the original topology")
    protocol.write(args.output, {"status": "PASS_ALPASIM_WAVE_LAYOUT_ONLY", "episodes": 5250, "wave_episode_counts": [w["episodes"] for w in waves],
        "clips_per_rank": args.clips_per_rank, "layout": protocol.fingerprint(args.reference_layout),
        "original_files_unchanged": True, "eligible_to_launch": False, "worker_adapter_replay": "no simulation"}, immutable=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    planning = modes.add_parser("draft")
    planning.add_argument("--reference-layout", type=Path, required=True)
    planning.add_argument("--output", type=Path, required=True)
    prep = modes.add_parser("prepare")
    for key in ("plan", "gate", "schedule"):
        prep.add_argument(f"--{key}", type=Path, required=True)
    prep.add_argument("--gate-submission", type=Path, default=GATE_SUBMISSION)
    for mode in (planning, prep):
        mode.add_argument("--clips-per-rank", type=int, default=1)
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
    if args.mode == "draft":
        draft(args)
    else:
        args.schedule = protocol.local(args.schedule)
        if args.mode == "prepare":
            payload = schedule(protocol.local(args.plan), protocol.local(args.gate), args.clips_per_rank,
                               protocol.local(args.gate_submission))
            protocol.write(args.schedule, payload, immutable=True)
            print(protocol.digest(args.schedule), flush=True)
        else:
            args.output = protocol.local(args.output)
            if args.mode == "worker":
                rank_wave(args)
            else:
                config = bound(args.schedule, args.schedule_sha)
                (launch if args.mode == "run" else verify)(args, config)
