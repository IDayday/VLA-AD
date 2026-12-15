"""Wait for complete main-seed scores, extend by two epochs, then release NAVHARD."""
import json
import os
import time
from source_data import ROOT,read,write
from adaptive_jobs import CANON,extension,final_navhard,GROUP,MAIN
from continuation_policy import decide


if __name__=="__main__":
    write(ROOT/"records/adaptive-controller-owner.json",dict(pid=os.getpid(),started_at=time.time(),pid_namespace=os.readlink("/proc/self/ns/pid")))
    last=None
    while True:
        rows=[]
        for file in (CANON).glob("navtest-epoch-*.json"):
            row=read(file)
            assert row["status"]=="PASS" and row["coverage"]==12146 and row["seed"]==20261121
            rows.append(row)
        decision=decide(rows)
        if decision["status"]=="CONTINUE":
            queued=extension(decision["next_epochs"][-1])
            decision["next_batch"]=queued
        elif decision["status"]=="STOP":
            final_navhard(decision["through_epoch"],decision)
        write(ROOT/"records/adaptive-decision.json",decision)
        if decision!=last:
            print(json.dumps(decision),flush=True)
            last=decision
        if decision.get("next_batch",{}).get("status")=="NEEDS_NODES":
            raise SystemExit(10)
        if decision["status"]=="STOP":
            break
        time.sleep(30)
