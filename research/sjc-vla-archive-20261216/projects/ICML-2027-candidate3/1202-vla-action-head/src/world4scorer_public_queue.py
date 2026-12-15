"""Register the public comparator only after its real DSW and 16-device gates."""

import argparse
import fcntl
from pathlib import Path

from credit_inertia import TASK, identity, publish, read
from queue_job import submit
from world4scorer_public import CHECKPOINT, EVIDENCE, ORDER, ROOT, UPSTREAM
from world4scorer_public_report import NATIVE


PREFIX = "c3-1202-world4scorer"
SH = "src/world4scorer_public.sh"
SOURCES = [SH, "src/on_node.sh", "src/world4scorer_public_queue.py", "src/world4scorer_public.py",
           "src/world4scorer_public_control.py", "src/world4scorer_public_report.py", "src/credit_inertia_agentinput.py",
           "src/credit_inertia_agentinput_export.py", "src/credit_inertia_formal_data.py", "src/tracking_geometry.py"]
AUTHOR = [UPSTREAM / name for name in (
    "navsim/agents/drivoR/drivor_agent.py", "navsim/agents/drivoR/drivor_features.py",
    "navsim/agents/drivoR/drivor_model.py", "navsim/agents/drivoR/layers/image_encoder/dinov2_lora.py",
    "navsim/planning/script/config/common/agent/drivoR.yaml", "navsim/planning/script/run_pool_dump.py",
    "tools/inertial_reranking/run_navsim_v2.sh", "tools/inertial_reranking/rerank.py",
    "tools/inertial_reranking/simulate_candidates.py")]


def local(paths):
    return [str(Path(path).relative_to(TASK)) for path in paths]


def ensure(suffix, gpus, cpus, memory, priority, argv, sources, after=(), files=()):
    name = f"{PREFIX}-{suffix}"
    target = TASK / "evidence" / f"{name}-submission.json"
    dependencies = local(files)
    required = [*SOURCES, *local([*AUTHOR, EVIDENCE / "assets.json", ORDER]), *sources]
    if not target.exists():
        submit(name, gpus, cpus, memory, priority, ["bash", SH, *argv], code=required, after=after, status=dependencies)
    receipt = read(target)
    if (receipt["id"], receipt["priority"], receipt["resources"]["gpus"], receipt["after"]) != (
            name, priority, gpus, list(after)):
        raise ValueError(f"Different World4Scorer task already registered for {suffix}")
    return name, str(target)


def gate():
    fixture = ROOT / "fixture"
    current = read(fixture / "PASS.json")
    motion = read(fixture / "predictions/PASS.json")
    replay = read(EVIDENCE / "independent-slot-fixture.json")
    if (current["status"], current["rows"], current["official_current_forward_exact_fixture"],
            motion["status"], motion["stock_original_lam0_lam1_actions_exact"], replay["status"],
            replay["checked_slots"], replay["exact_candidate_and_logits_parity"]) != (
            "PASS", 4, True, "PASS", True, "PASS", 16, True):
        raise ValueError("A complete, true single-device author parity is required")
    paths = (fixture / "PASS.json", fixture / "predictions/PASS.json", EVIDENCE / "independent-slot-fixture.json")
    name, first = ensure("16gate-infer-v1", 16, 48, 300, 9, ("infer", "gate"), (), files=paths)
    _, second = ensure("16gate-replay-v1", 0, 16, 32, 9, ("replay", "gate", "12"),
                       ("src/native/score.py",), after=(name,), files=(ROOT / "gate/PASS.json",))
    publish(EVIDENCE / "gate-queue.json", {"status": "PASS", "submitted": [first, second],
            "full_registration_after_any_gate_failures": False, "scope": "released external camera model"})


def full(gate_run=None):
    current = read(ROOT / "gate/PASS.json")
    accepted = ROOT / "gate/predictions/PASS.json"
    replay = read(accepted)
    if (current["status"], current["rows"], current["world"], current["replica_count"], replay["status"],
            replay["rows"], replay["stock_original_lam0_lam1_actions_exact"]) != ("PASS", 128, 16, 4, "PASS", 128, True):
        raise ValueError("Do not submit the full public comparison until the genuine 16-device gate is accepted")
    gate_run = gate_run or f"{PREFIX}-16gate-replay-v1"
    infer, first = ensure("full-infer-v1", 16, 52, 320, 10, ("infer", "full"), (),
                         after=(gate_run,), files=(accepted,))
    proposal, second = ensure("full-replay-v1", 0, 56, 140, 10, ("replay", "full", "48"),
                              ("src/native/score.py",), after=(infer,), files=(ROOT / "full/PASS.json",))
    expected = ROOT / "full/predictions/PASS.json"
    scorer = ("src/native/score_many.py", "src/native/score.py", "src/native/paired_native.py", "src/credit_inertia_select.py")
    v2, third = ensure("full-native-v22-v1", 0, 56, 140, 10, ("native", "v2.2", "48"), scorer,
                       after=(proposal,), files=(expected,))
    _, fourth = ensure("full-native-v11-v1", 0, 56, 140, 11, ("native", "v1.1", "48"), scorer,
                       after=(v2,), files=(expected, NATIVE / "v2.2/COMPLETE.json"))
    publish(EVIDENCE / "full-queue.json", {"status": "PASS", "submitted": [first, second, third, fourth],
            "16_device_gate_sha256": identity(accepted), "scope": "Full released external-camera NAVTEST",
            "accepted_rows": 12146, "checkpoint_sha256": identity(CHECKPOINT), "lambda": 1})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("gate", "full"))
    p.add_argument("--gate-job", choices=(f"{PREFIX}-16gate-replay-v1", f"{PREFIX}-16gate-replay-r1"))
    args = p.parse_args()
    with (EVIDENCE / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.phase == "gate":
            gate()
        else:
            full(args.gate_job)
