"""Release AlpaSim wave 2 after wave 1 proves complete and meets the wall-clock limit."""

import argparse
from math import isfinite
from pathlib import Path
from types import SimpleNamespace

import zero_wave_alpa as alpa
from zero_wave_alpa_receipt import publish_ready


TASK = alpa.protocol.TASK
EVIDENCE = TASK / "evidence/zero_wave"
REGISTRY = EVIDENCE / "alpa-queue-registry.json"
PILOT = EVIDENCE / "alpa-gate-and-wave-readiness.json"
QUEUE = Path("/mnt/workspace/compute-pool/pools/main")
OUTPUT = TASK / "runs/zero_wave_alpa_full"
ACTIVE_JOB = "c3-1202-alpa-wave-01-v1"
PILOT_JOB = "c3-1202-alpa-control-16gate-v1"
CAUTION_SECONDS = 35 * 60
LIMIT_SECONDS = 40 * 60


def ready_path(wave):
    return EVIDENCE / f"alpa-wave-{wave:02d}-ready.json"


def need(wave):
    return {"path": str(ready_path(wave)), "status": "PASS"}


def review_timing(seconds):
    if isinstance(seconds, bool) or not isinstance(seconds, (float, int)) or not isfinite(seconds) or seconds <= 0:
        raise ValueError("Missing positive finite wall-clock time for AlpaSim wave 1")
    return {"status": "PASS" if seconds <= LIMIT_SECONDS else "REVIEW_REQUIRED",
            "wall_seconds": seconds, "warning_after_seconds": CAUTION_SECONDS,
            "review_after_seconds": LIMIT_SECONDS, "above_35_min": seconds > CAUTION_SECONDS}


def check_receipt(path, task, scope):
    evidence = alpa.protocol.read(alpa.protocol.assert_file(path))
    if evidence["id"] != task or evidence["priority"] != 14:
        raise ValueError(f"Unexpected formal queue identity for {scope}")
    return evidence


def audit_registry(check_live):
    registry, pilot = map(alpa.protocol.read, (REGISTRY, PILOT))
    if registry["status"] != "PASS" or not registry["wave_1_timing_review_required"]:
        raise ValueError("Missing the original decision to wait for actual wave 1 timing")
    schedule = alpa.protocol.assert_file(registry["schedule"])
    sha = registry["schedule"]["sha256"]
    roster = alpa.bound(schedule, sha)
    if (pilot["status"], pilot["world"], pilot["gate_episodes"], pilot["full_schedule"], pilot["waves"]) != (
            "PASS", 16, 32, registry["schedule"], 55):
        raise ValueError("Pilot and full campaign use different approved sources")
    jobs = registry["wave_jobs"]
    if [job["wave"] for job in jobs] != list(range(1, 56)) or roster["episodes"] != 5250:
        raise ValueError("The frozen AlpaSim roster must cover all 55 waves and 5,250 episodes")
    for job in jobs:
        wave = job["wave"]
        task = f"c3-1202-alpa-wave-{wave:02d}-v1"
        rc = check_receipt(job["receipt"], task, wave)
        argv = rc["argv"]
        if (job["id"] != task or rc["resources"]["gpus"] != roster["world"] or
                rc["after"] != ([PILOT_JOB] if wave == 1 else []) or
                rc["requires_status"] != ([] if wave == 1 else [need(wave - 1)]) or
                argv[argv.index("--wave") + 1] != str(wave) or argv[argv.index("--schedule-sha") + 1] != sha or
                alpa.protocol.local(TASK / argv[argv.index("--receipt") + 1]) != ready_path(wave) or
                ("--defer-first-release" in argv) != (wave == 1)):
            raise ValueError(f"Formal AlpaSim dependency does not match wave {wave}")
        if check_live and alpa.protocol.read(QUEUE / "tasks" / f"{task}.json") != rc:
            raise ValueError(f"Formal registered task was not found intact in the queue for wave {wave}")
    task = "c3-1202-alpa-wave-full-verify-v1"
    last = check_receipt(registry["verification_job"], task, "full verifier")
    if last["resources"]["gpus"] != 0 or last["requires_status"] != [need(55)] or "verify" not in last["argv"]:
        raise ValueError("Original full verifier must wait for wave 55 coverage")
    if check_live and alpa.protocol.read(QUEUE / "tasks" / f"{task}.json") != last:
        raise ValueError("The original full verifier is missing or changed in the registered queue")
    return schedule, roster, sha


def release():
    schedule, roster, sha = audit_registry(check_live=False)
    table = QUEUE / "results" / f"{ACTIVE_JOB}.json"
    if alpa.protocol.read(table)["status"] != "COMPLETE":
        raise RuntimeError("AlpaSim wave 1 must exit successfully")
    folder = alpa.wave_dir(OUTPUT, 1)
    alpa.accepted_wave(OUTPUT, roster, 1, sha)
    if alpa.protocol.read(OUTPUT / "RUN.json") != roster["run"]:
        raise ValueError("AlpaSim wave 1 used different original ranks, model or devices")
    timing = alpa.protocol.read(folder / "TIMING.json")
    if timing["episodes"] != roster["waves"][0]["episodes"]:
        raise ValueError("Actual wave 1 time covers a different number of rollouts")
    record = review_timing(timing["wall_seconds"]) | {"schedule_sha256": sha, "episodes": timing["episodes"],
            "pilot_receipt": alpa.protocol.fingerprint(PILOT), "queue_completion": alpa.protocol.fingerprint(table),
            "wave_cover": alpa.protocol.fingerprint(folder / "COMPLETE.json"),
            "timing_receipt": alpa.protocol.fingerprint(folder / "TIMING.json")}
    alpa.protocol.write(EVIDENCE / "alpa-wave-01-duration-review.json", record, immutable=True)
    if record["status"] != "PASS":
        raise RuntimeError(f"Wave 1 took {record['wall_seconds'] / 60:.2f} minutes; wave 2 is held for review")
    publish_ready(SimpleNamespace(output=OUTPUT, wave=1, schedule_sha=sha, schedule=schedule, receipt=ready_path(1)), roster)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "release"))
    args = parser.parse_args()
    if args.action == "audit":
        _, roster, sha = audit_registry(check_live=True)
        print(f"PASS {len(roster['waves'])} registered waves, {roster['episodes']} official episodes ({sha})")
    else:
        release()
