"""Phase 6 uses the Phase 5 train and NavSafe entrypoints against a new index."""
import argparse
import sys

from common import BASE, DATA, DRIVER, DRIVER_PY, GROUP, NAVSAFE, POOL, REC, TASK, WORK, read, write
sys.path.insert(0,str(POOL))
from poollib.common import Pool, read as pool_read
from poollib.queue import submit

STATE=Pool(POOL/"pools/main")
CODE=TASK/"code/phase6"
SHARED=TASK/"code/phase5"
MARKER="/dev/shm/wm2-p3-navsafe-no-h51-20261214"


def record(name, argv, paths, gates, code, after=(), evaluation=False, timeout=10800):
    ident=f"{GROUP}-{name}"
    existing=STATE.path/"tasks"/f"{ident}.json"
    if existing.is_file():
        return pool_read(existing)
    try:
        spec=submit(STATE,list(map(str,argv)),128 if evaluation else 96,1200 if evaluation else 700,
                    gpus=16,ident=ident,group=GROUP,priority=102 if evaluation else 100,cwd=str(TASK),
                    environment={"PYTHONPATH":f"{CODE}:{SHARED}"} if evaluation else {},
                    labels={"mode":"production"},after=list(after),
                    required_paths=[MARKER,*map(str,paths)],code_files=list(map(str,code)),
                    requires_status=[dict(path=str(p),status="PASS") for p in gates],
                    timeout_seconds=timeout,stall_seconds=3000 if evaluation else 1800)
    except FileExistsError:
        return pool_read(existing)
    write(REC/f"{name}-task.json",spec)
    print("SUBMITTED",ident,flush=True)
    return spec


def training():
    assert read(DATA)["status"]=="PASS"
    inputs=[BASE/"model.safetensors",DATA,"/usr/local/PPU_SDK/envsetup.sh"]
    shared=[SHARED/"train.py",SHARED/"common.py",CODE/"common.py",CODE/"run_fit.sh"]
    record("smoke16",["bash",CODE/"smoke16.sh"],inputs,[REC/"dsw.json"],shared+[CODE/"smoke16.sh"])
    record("train",["bash",CODE/"run_fit.sh","formal"],inputs,[WORK/"smoke16/accepted.json"],
           shared+[CODE/"queue_jobs.py",SHARED/"evaluate.py"],after=[f"{GROUP}-smoke16"])


def benchmark(label, attempt="v1"):
    if label=="baseline":
        # The second run starts from the same checkpoint. Its new NavSafe
        # comparison reuses the accepted result from the first run.
        return
    gate=WORK/"train"/f"epoch-{int(label[1]):02d}"/"accepted.json"
    if not gate.is_file():
        return
    name=f"navsafe-{label}"+(f"-{attempt}" if attempt!="v1" else "")
    return record(name,["python3","-B","-m","evaluate",label,"--attempt",attempt],
         [NAVSAFE/"data/full_test",NAVSAFE/"harmonizer/harmonizer_nontemporal.pt",DRIVER_PY,DRIVER,gate.parent/"native"],
         [gate],[CODE/"common.py",SHARED/"common.py",SHARED/"evaluate.py"],evaluation=True,timeout=14400)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("train","eval"))
    p.add_argument("label",nargs="?")
    p.add_argument("--attempt",default="v1")
    a=p.parse_args()
    if a.action=="train":
        training()
    else:
        benchmark(a.label,a.attempt)

