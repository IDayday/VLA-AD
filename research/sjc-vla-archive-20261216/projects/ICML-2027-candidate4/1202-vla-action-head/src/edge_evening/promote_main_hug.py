"""Advance the two main corrected-heading rollouts without preempting either node."""

from datetime import datetime, timezone
import subprocess
from time import monotonic, sleep

import prioritize_corrected_comparison as previous
from reprioritize import POOL, T, digest, read
from transfer_new import unchanged


PRIORITY = -16
HUG_NODE = "dlc1y655hnd6ohva"
NAVSAFE_NODE = "dlch36bkb1sl1c3u"
PRIMARY = {name: pair for name, pair in previous.JOBS.items() if pair[1] in ("local-nominee", "local-hard-behavior")}
FULL = "runtime/edge-evening/hugsim/corrected_heading_v1"


def main():
    receipt = T / "records/edge-cluster/hugsim-primary-rollout-priority.json"
    if receipt.is_file():
        return
    planned = {}
    for original, (old_node, arm) in previous.JOBS.items():
        old_name = original + "-maincmp-p12"
        is_primary = original in PRIMARY
        previous.PRIORITY = PRIORITY if is_primary else -12
        target_node = HUG_NODE if is_primary else old_node
        plan = previous.prepare(old_name, old_node, arm)
        if plan:
            path, spec, _, argv = plan
            new = original + ("-primary-p16" if is_primary else "-post-primary-p12")
            needs = [] if arm == "local-nominee" else [f"{FULL}/local-nominee/full/complete.json"]
            if not is_primary:
                needs.append(f"{FULL}/local-hard-behavior/full/complete.json")
            argv[3] = new
            argv[argv.index("--job") + 1] = target_node
            for need in needs:
                cut = argv.index("--")
                argv[cut:cut] = ["--require-input", need]
            planned[old_name] = path, spec, new, argv, old_node, target_node, needs, previous.PRIORITY
    now = datetime.now(timezone.utc)
    archive = POOL / "archive" / ("c4-hug-primary-rollouts-" + now.strftime("%Y%m%dT%H%M%S%fZ"))
    archive.mkdir()
    moved, complete = {}, {}
    try:
        for old, row in planned.items():
            path = row[0]
            if not previous.claimed(old):
                path.rename(archive / path.name)
                moved[old] = row
        limit = monotonic() + 75
        nodes = {v[4] for v in moved.values()}
        while nodes and any(datetime.fromisoformat(read(POOL / "nodes" / (node + "-master-0") / "LIVE.json")["time"]).timestamp()
                            < now.timestamp() + 8 for node in nodes):
            if monotonic() > limit:
                raise RuntimeError("No fresh worker heartbeat during safe handover")
            sleep(2)
        for old, (path, spec, new, argv, old_node, target_node, needs, priority) in moved.items():
            if previous.claimed(old):
                continue
            subprocess.run(argv, cwd=T, check=True, stdout=subprocess.DEVNULL)
            target = POOL / "tasks" / (new + ".json")
            updated = read(target)
            expected_argv = list(spec["argv"])
            expected_argv[expected_argv.index("--job") + 1] = target_node
            expected_paths = [p for p in spec["required_paths"] if not p.endswith("/" + old_node)]
            expected_paths += [str(T / path) for path in needs] + [spec["required_paths"][-1].replace(old_node, target_node)]
            routing = {"id", "submitted", "submitted_ns", "priority", "argv", "required_paths"}
            if ({k for k in spec if spec[k] != updated[k]} - routing or updated["priority"] != priority
                    or updated["argv"] != expected_argv or updated["required_paths"] != expected_paths):
                raise ValueError("Reprioritization changed the native rollout signature")
            original = archive / path.name
            complete[old] = {"replacement": new, "old_definition": str(original), "old_sha256": digest(original),
                             "new_sha256": digest(target), "old_node": old_node, "node": target_node,
                             "priority": priority, "additional_dependencies": needs}
            print(new, flush=True)
    finally:
        for old, (path, _, new, *_rest) in moved.items():
            if old not in complete and not (POOL / "tasks" / (new + ".json")).is_file():
                (archive / path.name).rename(path)
    unchanged(receipt, {"primary_priority": PRIORITY, "hugsim_primary_node": HUG_NODE, "navsafe_primary_node": NAVSAFE_NODE,
                        "replaced": complete,
                        "already_claimed": sorted(set(x + "-maincmp-p12" for x in previous.JOBS) - set(complete))})


if __name__ == "__main__":
    main()
