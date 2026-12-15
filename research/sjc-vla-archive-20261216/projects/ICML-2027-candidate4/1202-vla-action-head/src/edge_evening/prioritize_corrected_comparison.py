"""Place the four corrected-heading comparisons behind both main external pairs."""

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

from reprioritize import POOL, T, digest, read


PRIORITY = -12
JOBS = {
    "c4-e4-hug-local-nominee-corrected_heading_v1": ("dlch36bkb1sl1c3u", "local-nominee"),
    "c4-e4-hug-local-hard-behavior-corrected_heading_v1": ("dlc1y655hnd6ohva", "local-hard-behavior"),
    "c4-e4-heading-winner-full": ("dlch36bkb1sl1c3u", "winner"),
    "c4-e4-matchedpoint-corrected_heading_v1": ("dlc1y655hnd6ohva", "world-point-v2"),
}


def claimed(name):
    return any((POOL / key / (name if key == "claims" else f"{name}.json")).exists()
               for key in ("claims", "results", "invalid"))


def prepare(name, node, arm):
    path = POOL / "tasks" / f"{name}.json"
    recorded = T / "records/edge-cluster/tasks" / path.name
    if claimed(name):
        return None
    old = read(path)
    if (digest(path) != digest(recorded) or old["group"] != "c4-vla1202-edge" or old["resources"]["gpus"] != 16
            or old["argv"][-5:] != ["src/edge_evening/hug.py", "launch", "corrected_heading_v1", arm, "full"]
            or old["argv"][old["argv"].index("--job") + 1] != node):
        raise ValueError(f"Unexpected production scope {name}")
    new = f"{name}-maincmp-p12"
    r = old["resources"]
    call = [sys.executable, "-B", "src/edge_cluster/submit.py", new, "--job", node, "--gpus", "16",
            "--cpus", str(r["cpus"]), "--mem", str(r["memory_gb"]), "--priority", str(PRIORITY)]
    for code, checksum in old["code_files"].items():
        local = Path(code.replace("{workspace}", str(T.parents[1])))
        if digest(local) != checksum:
            raise ValueError(f"Signed source changed: {local}")
        if local.name != "node.py":
            call += ["--code", str(local.relative_to(T))]
    for need in old["required_paths"]:
        if not need.startswith("/dev/shm/"):
            call += ["--require-input", str(Path(need).relative_to(T))]
    for predecessor in old["after"]:
        call += ["--after", predecessor]
    call += ["--", *old["argv"][old["argv"].index("--") + 1:]]
    return path, old, new, call


def main():
    targets = {name: prepare(name, *scope) for name, scope in JOBS.items()}
    now = datetime.now(timezone.utc)
    archive = POOL / "archive" / ("c4-corrected-heading-main-comparison-" + now.strftime("%Y%m%dT%H%M%S%fZ"))
    archive.mkdir()
    taken = {}
    for name, data in targets.items():
        if data is not None and not claimed(name):
            path, _, _, _ = data
            path.rename(archive / path.name)
            taken[name] = data
    completed = {}
    try:
        end = monotonic() + 75
        nodes = {JOBS[name][0] for name in taken}
        while any(datetime.fromisoformat(read(POOL / "nodes" / (node + "-master-0") / "LIVE.json")["time"]).timestamp()
                  < now.timestamp() + 8 for node in nodes):
            if monotonic() > end:
                raise RuntimeError("Worker heartbeat did not confirm that the old ready list was discarded")
            sleep(2)
        for name, (path, old, new, command) in taken.items():
            if claimed(name):
                continue
            subprocess.run(command, cwd=T, check=True, stdout=subprocess.DEVNULL)
            published = POOL / "tasks" / f"{new}.json"
            revised = read(published)
            changed = {key for key in old if old[key] != revised[key]}
            if not changed <= {"id", "priority", "submitted", "submitted_ns"} or revised["priority"] != PRIORITY:
                raise ValueError(f"The new registration changed the frozen operation: {changed}")
            completed[name] = {"replacement": new, "prior_priority": old["priority"], "priority": PRIORITY,
                               "archived": str(archive / path.name), "old_sha256": digest(archive / path.name),
                               "new_sha256": digest(published), "node": JOBS[name][0], "arm": JOBS[name][1]}
            print(new, flush=True)
    finally:
        for name, (path, _, new, _) in taken.items():
            if name not in completed and not (POOL / "tasks" / f"{new}.json").is_file():
                (archive / path.name).rename(path)
        receipt = T / "records/edge-cluster/hugsim-main-comparison-priority.json"
        receipt.write_text(json.dumps({"replacements": completed, "priority": PRIORITY,
                                       "external_main_pairs_remain_first_priority": -13}, indent=2) + "\n")


if __name__ == "__main__":
    main()
