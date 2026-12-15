"""Bind the configured eight-card worker after reading its current identity."""
from datetime import datetime, timezone
import json
import subprocess
import sys
import time

from prepare import PROJECT, WORK, read, write

JOB = "dlcodvw972lndntg"
NODE = JOB+"-master-0"
POOL = PROJECT.parent/"compute-pool"


def main():
    pool_state = POOL/"pools/main"
    node_path = pool_state/"nodes"/NODE
    receipt = WORK/"node-eight-admitted.json"
    while not (WORK/"recheck/acceptance.json").exists():
        try:
            hello = read(node_path/"HELLO.json")
            live = read(node_path/"LIVE.json")
        except (OSError, json.JSONDecodeError):
            time.sleep(10)
            continue
        fresh = (datetime.now(timezone.utc)-datetime.fromisoformat(live["time"])).total_seconds() < 90
        if not (fresh and live["session"] == hello["session"] and
                hello["labels"].get("qwen-batch4-eight") == "admitted"):
            time.sleep(15)
            continue
        assert live["instance_id"] == hello["instance_id"] == JOB
        assert hello["devices"] == list(range(8)) and hello["gpu_groups"] == [hello["devices"]]
        assert hello["cpu_count"] >= 73 and hello["memory_gb"] >= 131
        check = subprocess.run([sys.executable, "-B", str(PROJECT.parent/"dlc-job-monitor/wait_for_jobs.py"),
                                JOB, "--check", "--run-dir", str(WORK/f"node-eight-ready-{time.time_ns()}")],
                               check=True, capture_output=True,text=True)
        if json.loads(check.stdout)["jobs"][0]["status"] != "Running":
            time.sleep(15)
            continue
        binding = pool_state/"bindings"/f"{NODE}.json"
        if not binding.exists():
            assert live["status"] == "UNBOUND" and not live["tasks"]
            subprocess.run([str(POOL/"bin/pool"), "bind", "--job-id", JOB, "--node", NODE],check=True)
        bound = read(binding)
        assert bound["instance_id"] == JOB and bound["fingerprint"] == hello["fingerprint"]
        assert bound["status"] == "BOUND"
        write(receipt,{"status":"accepted","job_id":JOB,"node":NODE,
                       "cards":len(hello["devices"]), "cpu_count":hello["cpu_count"], "memory_gb":hello["memory_gb"]})
        print("Bound", JOB, flush=True)
        return


if __name__ == "__main__":
    main()
