"""Resume the node queue after its current owner exits, using the same outputs.

An existing node lock is allowed to finish naturally. This supervisor never
signals running learners, evaluators, reservation processes, or other jobs.
"""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import time

from queue32 import read_progress

p = argparse.ArgumentParser()
p.add_argument("--env",type=Path,required=True)
p.add_argument("--out",type=Path,required=True)
a = p.parse_args()
entry = Path(__file__).resolve().with_name("node32.sh")
with (a.out/"supervisor.lock").open("a") as own:
    fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        with (a.out/"node.lock").open("a") as node:
            fcntl.flock(node,fcntl.LOCK_EX)
            state = read_progress(a.out/"seed901931/queue.json")
            arms = state.get("arms",[])
            finished = state.get("finished",{})
            evals = [k for k,v in finished.items() if "/" in k and v == 0]
            complete = (len(arms)==3 and all(finished.get(arm)==0 for arm in arms)
                        and len(evals)==2+21*len(arms))
        if complete:
            print("all assigned training and evaluation tasks completed",flush=True)
            break
        with (a.out/"node.log").open("ab") as log:
            rc = subprocess.call(["bash",str(entry),str(a.env)],stdout=log,stderr=log)
        print(json.dumps(dict(time=time.time(),node_entry_returncode=rc)),flush=True)
        time.sleep(30)
