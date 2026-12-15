"""Schedule a separate, read-only audit of World4Scorer's finite transitions."""

import argparse

from credit_inertia import TASK, identity, publish, read
from queue_job import submit
from world4scorer_public import EVIDENCE, ROOT


SH = "src/world4scorer_public_mechanism.sh"
CODE = (SH, "src/on_node.sh", "src/world4scorer_public_mechanism.py", "src/world4scorer_public_mechanism_queue.py",
        "src/world4scorer_public.py", "src/world4scorer_public_control.py", "src/native/score.py",
        "src/credit_inertia.py", "src/credit_inertia_formal_data.py", "src/tracking_geometry.py")


def register(scope, replay):
    if scope == "gate":
        fixture = EVIDENCE / "mechanism-fixture.json"
        status = read(fixture)
        if status["status"] != "PASS" or status["rows"] != 4 or status["official_bool_checks"] < 768:
            raise ValueError("Require a true physical/frozen-policy mechanism fixture")
        name = f"c3-1202-world4scorer-mechanism-gate-{replay}"
        deps = [f"c3-1202-world4scorer-16gate-replay-{replay}"]
        need = (ROOT / "gate/predictions/PASS.json", fixture)
        cpus, workers, memory, priority = 16, 12, 36, 11
    else:
        gate = ROOT / "gate/mechanism/PASS.json"
        report = EVIDENCE / "mechanism-gate.json"
        status = read(gate)
        if (status["status"], status["rows"], status["report_sha256"]) != ("PASS", 128, identity(report)):
            raise ValueError("The mechanism must pass on the independent 128-W4 gate before full evaluation")
        name = "c3-1202-world4scorer-mechanism-full-v1"
        deps = [f"c3-1202-world4scorer-mechanism-gate-{replay}", "c3-1202-world4scorer-full-replay-v1"]
        need = (ROOT / "full/predictions/PASS.json", gate)
        cpus, workers, memory, priority = 48, 42, 120, 12
    path = TASK / "evidence" / f"{name}-submission.json"
    if not path.exists():
        submit(name, 0, cpus, memory, priority, ["bash", SH, scope, str(workers), replay], code=CODE, after=deps,
               status=[str(file.relative_to(TASK)) for file in need])
    proof = read(path)
    if (proof["id"], proof["after"], proof["resources"]["gpus"]) != (name, deps, 0):
        raise ValueError("The read-only mechanism queue changed")
    retry = "-r1" if scope == "gate" and replay == "r1" else ""
    publish(EVIDENCE / f"mechanism-{scope}-queue{retry}.json", {"status": "PASS", "job": name,
            "submission_sha256": identity(path), "official_five_arm_score_jobs_depend_on_this": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("gate", "full"))
    parser.add_argument("--replay", choices=("v1", "r1"), default="v1")
    args = parser.parse_args()
    register(args.scope, args.replay)
