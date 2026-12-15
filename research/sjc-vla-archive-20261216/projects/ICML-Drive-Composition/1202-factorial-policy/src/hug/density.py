"""Use unchanged registered single-device workers with multiple independent actors on each device."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
LOGS=HERE.parents[1]/"logs/hug"

def read(path):
    return json.loads(path.read_bytes())

def save(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,separators=(",",":"),allow_nan=False)+"\n")
    tmp.replace(path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("--panel",required=True,choices=("projection","clock","calibration"))
    p.add_argument("--density",type=int,choices=(1,2),required=True)
    a=p.parse_args()
    if Path(a.run).name!=a.run or a.run in ("",".",".."):
        p.error("Expected a run directory name")
    out=LOGS/a.run
    path=out/"protocol.json"
    contract=read(path)
    expected={"projection":{"low","high","rlsmooth","mid"},"clock":{"anchored","free_clock","retime"},"calibration":{"phase_rl"}}[a.panel]
    arms={r["arm"] for r in contract["cases"]}
    if not arms or not arms<=expected:
        raise ValueError("Wrong registered arm family")
    # Frozen study code is checked by the pool. Protect single-card manual runs as well.
    for name,digest in contract["hashes"].items():
        src=Path(name)
        if src.name in ("clock_policy.py","policy.py","method.py","operators.py","comparators.py","fit.json"):
            frozen=out/"frozen-code"/("method.py" if src.name=="clock_policy.py" or src.parent.name=="calibration" and src.name=="policy.py" else src.name)
            if frozen.is_file():
                src=frozen
        if hashlib.sha256(src.read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Registered source changed: {name}")
    devices=os.getenv("CUDA_VISIBLE_DEVICES","0").split(",")
    if not all(devices) or len(set(devices))!=len(devices):
        raise ValueError("Invalid device mask")
    workers_for=(devices*a.density)[:len(contract["cases"])]
    with (out/".driver.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        launch=dict(density=a.density,devices=devices,worker_devices=workers_for,panel=a.panel,
                    run=a.run,protocol_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),started=time.time())
        launch_file=out/"launch-density.json"
        if launch_file.exists():
            prior=read(launch_file)
            if any(prior[k]!=launch[k] for k in ("density","panel","protocol_sha256")):
                raise ValueError("A prior attempt used another protocol/density")
        save(launch_file,launch)
        workers=[]
        try:
            for rank,device in enumerate(workers_for):
                env={**os.environ,"CUDA_VISIBLE_DEVICES":device,"HUG_PROJECTION_FROZEN":str(out/"frozen-code")}
                with (out/f"worker-{rank:02}.log").open("a") as stream:
                    workers.append(subprocess.Popen([HERE/a.panel/"run.sh",a.run,"--rank",str(rank),"--world",str(len(workers_for))],
                                                    env=env,stdout=stream,stderr=subprocess.STDOUT))
            failed=[i for i,w in enumerate(workers) if w.wait()]
            if failed:
                raise RuntimeError(f"Unsuccessful HUGSIM workers {failed}")
        finally:
            for w in workers:
                if w.poll() is None:
                    w.terminate()
            for w in workers:
                w.wait()
        cases=contract["cases"]
        rows=[read(out/"episodes"/c["scenario_id"]/str(c["seed"])/c["arm"]/"accepted.json") for c in cases]
        if [row["case"] for row in rows]!=cases:
            raise ValueError("Stored cases differ from the prospective registration")
        save(out/"acceptance.json",dict(complete=True,episodes=len(rows),protocol_sha256=launch["protocol_sha256"],receipts=rows))
        save(out/"completed-density.json",{**launch,"completed":time.time()})
        print(f"Accepted {len(rows)} episodes, density {a.density}.",flush=True)

if __name__=="__main__":
    main()
