"""Register the streaming HUGSIM waves behind the native mechanical gate."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median
import subprocess

from dec04_node import JOB, MARKER, NODE, POOL
from hug_online_dec04 import ARMS, RUNS
import zero_hug_protocol as protocol
from zero_hug_run import pair_root

TASK = protocol.TASK
QUEUE = POOL / "pools/main"
CODE = ["dec04_node.py", "hug_online_dec04.py", "hug_online_dec04.sh", "hug_online_dec04_report.py",
        "spatial_vlm_hug_release.py"]


def result_file(job):
    return QUEUE / "results" / f"{job}.json"


def verify_gate(job):
    result = protocol.read(result_file(job))
    assert result["status"] == "COMPLETE"
    claim = protocol.read(QUEUE / "claims" / job / "OWNER.json")
    assert claim["node"] == NODE
    plan_path = RUNS / "gate-plan.json"
    sha = protocol.digest(plan_path)
    config = protocol.read(plan_path)
    gate = RUNS / "gate"
    stage = gate / "proof/wave-00"
    proof = protocol.read(stage / "PASS.json")
    assert (proof["status"], proof["scope"], proof["pairs"], proof["plan_sha256"],
            proof["admitted_ranks"], proof["indices"], proof["outcomes_used_for_acceptance"]) == (
                "PASS", "gate", 16, sha, list(range(16)), list(range(16)), False)
    devices = set()
    coverage = defaultdict(lambda: defaultdict(Counter))
    times = defaultdict(list)
    error = 0
    for i, case in enumerate(config["cases"]):
        folder = stage / f"rank-{i:02d}"
        device = protocol.read(folder / "DEVICE.json")
        assert device["plan_sha256"] == sha
        devices.add(device["device"]["accelerator_identity"])
        paired = folder / f"pair-{i:04d}.json"
        row = protocol.read(paired)
        assert row["index"] == i and row["pair_sha256"] == protocol.digest(pair_root(gate, case) / "PAIR.json")
        for arm in ARMS:
            vals = row["coverage"][arm]
            error = max(error, vals["projection_error_pixels"])
            coverage[case["dataset"]][arm].update({k: vals[k] for k in ("frames", "prior_used", "changed")})
            times[arm].append(row["latency_ms"][arm])
    assert len(devices) == 16 and error <= .001
    assert all(by_arm[arm]["prior_used"] > 0 for by_arm in coverage.values() for arm in ARMS[1:])
    assert all(coverage[domain]["tracked"]["prior_used"] == 0 for domain in coverage)
    output = {
        "status":"PASS", "gate_job":job, "node":NODE, "distinct_accelerators":len(devices),
        "sets":16,"episodes":48,"max_projection_error_pixels":error,
        "by_domain":{d:dict(arms) for d, arms in coverage.items()},
        "median_mechanical_rank_ms":{arm:{k:median(t[k] for t in v) for k in v[0]} for arm, v in times.items()},
        "plan":protocol.fingerprint(plan_path), "gate":protocol.fingerprint(stage / "PASS.json"),
        "wall_seconds":proof["wall_seconds"], "opened_scores":False,
    }
    protocol.write(RUNS / "GATE-AUDIT.json", output, immutable=True)
    return output


def submit(job, gate, gpus, cpus, memory, condition, cmd, *, condition_status="PASS"):
    args = [str(POOL / "bin/pool"), "submit", "--id", job, "--group", "c3-1204",
            "--gpus", str(gpus), "--cpus", str(cpus), "--mem-gb", str(memory), "--priority", "12",
            "--label", "mode=production", "--require-path", str(MARKER), "--after", gate,
            "--require-status", f"{condition}={condition_status}"]
    for code in CODE:
        args.extend(["--code", str(TASK / "src" / code)])
    args.extend(["--", "{python}", "-B", str(TASK / "src/dec04_node.py"), "run", *cmd])
    existing = QUEUE / "tasks" / f"{job}.json"
    entry = protocol.read(existing) if existing.is_file() else json.loads(subprocess.check_output(args, text=True))
    assert (entry["id"], entry["after"], entry["required_paths"]) == (job, [gate], [str(MARKER)])
    assert len(entry["requires_status"]) == 1
    rule = entry["requires_status"][0]
    assert rule["status"] == condition_status and Path(rule["path"].replace("{workspace}", "/mnt/workspace")) == condition
    assert entry["argv"][-len(cmd):] == cmd
    protocol.write(RUNS / "queue" / f"{job}.json", entry, immutable=True)
    return job


def wave_job(wave, retry):
    return f"c3-1204-hug-online-wave-{wave:02d}-v{retry}"


def wave_proof(wave):
    return RUNS / "full" / "proof" / f"wave-{wave:02d}" / "PASS.json"


def queue(gate, retry_wave, retry):
    gate_audit = verify_gate(gate)
    mark = protocol.read(RUNS.parent / "node-marker.json")
    binding = protocol.read(QUEUE / "bindings" / f"{NODE}.json")
    assert (mark["hostname"], mark["job"], mark["marker"], binding["instance_id"], binding["status"]) == (
        NODE, JOB, str(MARKER), JOB, "BOUND")
    if retry_wave is None:
        waves = range(1, 29)
    else:
        failed = result_file(wave_job(retry_wave, retry-1))
        assert protocol.read(failed)["status"] in {"FAILED", "LOST", "TIMED_OUT"}
        assert not wave_proof(retry_wave).is_file()
        waves = [retry_wave]
    for i in waves:
        proof = wave_proof(i-1) if i > 1 else RUNS / "GATE-AUDIT.json"
        job = submit(wave_job(i, retry), gate, 16, 62, 370, proof,
                     ["bash", "src/hug_online_dec04.sh", "launch", "--scope", "full", "--wave", str(i)])
        print(job, flush=True)
    if retry_wave is None:
        verifier = submit("c3-1204-hug-online-verify-v1", gate, 0, 16, 32, wave_proof(28),
                          ["python", "-B", "src/hug_online_dec04_report.py", "verify"])
        readout = submit("c3-1204-hug-online-release-v2", verifier, 0, 12, 24, RUNS / "full" / "COVERAGE.json",
                         ["python", "-B", "src/hug_online_dec04_report.py", "release"],
                         condition_status="PASS_HUGSIM_STREAMING_COVERAGE")
        print(verifier, readout, gate_audit["node"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", default="c3-1204-hug-online-gate-v1")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--retry-wave", type=int, choices=range(1, 29))
    parser.add_argument("--retry", type=int, default=1)
    options = parser.parse_args()
    assert (options.retry_wave is None and options.retry == 1) or options.retry >= 2
    if options.verify_only:
        print(json.dumps(verify_gate(options.gate), ensure_ascii=False))
    else:
        queue(options.gate, options.retry_wave, options.retry)
