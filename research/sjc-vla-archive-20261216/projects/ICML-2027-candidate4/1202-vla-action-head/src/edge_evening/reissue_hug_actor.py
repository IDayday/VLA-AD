"""Reissue unclaimed native rollouts through the verified isolated actor implementation."""

from datetime import datetime
from pathlib import Path
import subprocess
import sys

from promote_main_hug import HUG_NODE
from prioritize_corrected_comparison import claimed
from reprioritize import POOL, T, digest, read
from transfer_new import unchanged


RUNNER = "src/edge_evening/hug_isolated_runner.py"
FIXED = "src/edge_evening/hug_fixed_readout.py"
FULL = "runtime/edge-evening/hugsim/corrected_heading_v1"
ENG = FULL + "/local-same-epsilon-ungated/smoke/complete.json"
POLICIES = "runtime/edge-evening/policies"
PARITY = "runtime/edge-evening/hug-control-diagnostic/isolated-actor-parity.json"


def main():
    record = T / "records/edge-cluster"
    hold = read(record / "hug-isolation-hold.json")
    node = read(POOL / "nodes" / (HUG_NODE + "-master-0") / "LIVE.json")
    if datetime.fromisoformat(node["time"]).timestamp() < datetime.fromisoformat(hold["utc"]).timestamp() + 8:
        raise ValueError("Wait for the assigned worker's fresh heartbeat before publishing")
    result = {}
    for job, entry in hold["held"].items():
        archive = Path(entry["file"])
        if claimed(job) or digest(archive) != entry["sha256"]:
            raise ValueError(f"The prior unclaimed job state changed: {job}")
        old = read(archive)
        previous = old["argv"][-5:]
        arm = previous[3]
        if previous[:3] != ["src/edge_evening/hug.py", "launch", "corrected_heading_v1"] or previous[4] != "full":
            raise ValueError("Changed native controller or coverage")
        scope = old["argv"][old["argv"].index("--job")+1]
        if scope != HUG_NODE:
            raise ValueError("The actor retry cannot move the rollout to another node")
        key = job + "-isolated"
        resources = old["resources"]
        cmd = [sys.executable, "-B", "src/edge_cluster/submit.py", key, "--job", scope, "--gpus", str(resources["gpus"]),
               "--cpus", str(resources["cpus"]), "--mem", str(resources["memory_gb"]), "--priority", str(old["priority"])]
        files = []
        for item, h in old["code_files"].items():
            path = Path(item.replace("{workspace}", str(T.parents[1])))
            if digest(path) != h:
                raise ValueError(f"The old rollout code changed {path}")
            if path.name != "node.py":
                files.append(str(path.relative_to(T)))
        for item in dict.fromkeys([*files, RUNNER, FIXED, "delivery/edge-g2-94-92/predict.py", "delivery/edge-g2-94-92/edge_g2_core.py"]):
            cmd += ["--code", item]
        prereqs = [str(Path(p).relative_to(T)) for p in old["required_paths"] if not p.startswith("/dev/shm/")]
        prereqs = list(dict.fromkeys([*prereqs, f"{POLICIES}/{arm}/isolated/hug-entry.json", PARITY, ENG]))
        for path in prereqs:
            cmd += ["--require-input", path]
        for task in old["after"]:
            cmd += ["--after", task]
        cmd += ["--", "{python}", "-u", "-B", RUNNER, *previous[1:]]
        target = POOL / "tasks" / (key + ".json")
        if not target.is_file():
            subprocess.run(cmd, cwd=T, check=True, stdout=subprocess.DEVNULL)
        new = read(target)
        if (new["argv"][-5:] != [RUNNER, *previous[1:]] or new["resources"] != resources or new["priority"] != old["priority"]
                or not set(old["required_paths"]) <= set(new["required_paths"])):
            raise ValueError("The actor replacement changed the rollouts' science or allocation")
        result[job] = {"rerun": key, "previous_sha256": entry["sha256"], "updated_sha256": digest(target), "mode": arm,
                       "native_condition": previous[2], "node": scope}
        print(key, flush=True)
    unchanged(record / "hugsim-isolated-actor-jobs.json", {"replacements": result, "smoke": ENG, "parity": PARITY})


if __name__ == "__main__":
    main()
