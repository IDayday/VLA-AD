"""Collect public platform minute samples for the two replay nodes."""

from types import SimpleNamespace
import json
import sys

from text_paths import NODES, PROJECT, WORK, read


def main():
    facility = PROJECT.parent / "compute-pool"
    sys.path.insert(0, str(facility))
    from poollib.common import atomic
    from poollib.lifetime import collect_once

    shared = facility / "pools/main"
    local = WORK / "utilization"
    for job in NODES:
        node = job + "-master-0"
        binding = shared / "bindings" / f"{node}.json"
        record = read(binding)
        if (record["instance_id"], record["node"], record["status"]) != (job, node, "BOUND"):
            raise ValueError(f"Binding changed for {job}")
        atomic(local / "bindings" / binding.name, record)
        path = f"nodes/{node}/HELLO.json"
        atomic(local / path, read(shared / path))
    pool = SimpleNamespace(path=local, shared_id=read(shared / "POOL.json")["shared_id"])
    print(json.dumps(collect_once(pool)), flush=True)


if __name__ == "__main__":
    main()
