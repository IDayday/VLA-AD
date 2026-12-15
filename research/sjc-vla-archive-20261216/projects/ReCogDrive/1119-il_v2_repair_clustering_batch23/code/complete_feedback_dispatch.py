"""Wait for reused in-flight v1 shards, then complete B23 merge dependencies."""
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
QUEUE = Path("/mnt/workspace/compute-pool/pools/main")
TASKS = ("b23_s0_gmm_k32_shard0_v1", "b23_s0_dbscan_k11_shard0_v1")


def main():
    deadline = time.monotonic() + 8 * 3600
    while time.monotonic() < deadline:
        try:
            completed = [json.loads((QUEUE / "results" / (task + ".json")).read_text())
                         for task in TASKS]
        except (FileNotFoundError, OSError):
            time.sleep(30)
            continue
        assert all(r["status"] in {"COMPLETE", "FAILED"} for r in completed)
        subprocess.run([sys.executable, "-u", "-B", str(ROOT / "code/dispatch_isolated_feedback.py")],
                       check=True)
        print("B23_FIRST_ROUND_MERGE_DEPENDENCIES_SUBMITTED", flush=True)
        return
    raise TimeoutError("The two existing feedback shards have no terminal receipts after eight hours")


if __name__ == "__main__":
    main()
