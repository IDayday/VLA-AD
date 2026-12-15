"""Submit the production train job, then start each NavSafe job when weights are ready."""
import argparse
import sys

from common import BASE, DRIVER, DRIVER_PY, GROUP, NAVSAFE, POOL, REC, TASK, WORK, read, write
sys.path.insert(0,str(POOL))
from poollib.common import Pool, read as pool_read
from poollib.queue import submit

POOL_STATE = Pool(POOL/"pools/main")
MARKER = "/dev/shm/wm2-p3-navsafe-no-h51-20261214"
CODE = TASK/"code/phase5"


def task(node, argv, cpus, memory, priority, gates=(), after=(), files=(), paths=(), timeout=10800, stall=1800):
    ident = f"{GROUP}-{node}"
    existing = POOL_STATE.path/"tasks"/f"{ident}.json"
    if existing.is_file():
        return pool_read(existing)
    source = [CODE/name for name in ("common.py",*files)]
    stamps = [{"path": str(path),"status":"PASS"} for path in gates]
    try:
        spec = submit(POOL_STATE,list(map(str,argv)),cpus,memory,gpus=16,ident=ident,
            group=GROUP,priority=priority,cwd=str(TASK),labels={"mode":"production"},after=list(after),
            required_paths=[MARKER,*map(str,paths)],requires_status=stamps,
            code_files=list(map(str,source)),timeout_seconds=timeout,stall_seconds=stall)
    except FileExistsError:
        return pool_read(existing)
    write(REC/f"{node}-task.json",spec)
    print("SUBMITTED",ident,flush=True)
    return spec


def training():
    paths = [BASE/"model.safetensors",REC/"data.json","/usr/local/PPU_SDK/envsetup.sh"]
    task("smoke16-r2",["bash",CODE/"smoke16.sh"],96,700,100,gates=[REC/"dsw.json"],
         files=["train.py","run.sh","smoke16.sh"],paths=paths,timeout=5400,stall=1200)
    task("train-r3",["bash",CODE/"run.sh","formal"],96,700,100,
         gates=[WORK/"smoke16/accepted.json"],after=[f"{GROUP}-smoke16-r2"],
         files=["train.py","run.sh","queue_jobs.py","evaluate.py"],paths=paths)


def benchmark(label, attempt="v1"):
    if label == "baseline":
        gates = [REC/"data.json"]
        earliest = (WORK/"train/steps/0001.json").is_file()
        if not earliest:
            return
    else:
        gates = [WORK/"train"/f"epoch-{int(label[1]):02d}"/"accepted.json"]
        if not gates[0].is_file():
            return
    tag = "navsafe-"+label+("-"+attempt if attempt!="v1" else "")
    return task(tag,["python3","-B",CODE/"evaluate.py",label,"--attempt",attempt],
        128,1200,100 if label=="baseline" else 101,gates=gates,files=["evaluate.py"],
        paths=[NAVSAFE/"data/full_test",NAVSAFE/"harmonizer/harmonizer_nontemporal.pt",DRIVER_PY,DRIVER,BASE],
        timeout=14400,stall=3000)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["train","eval"])
    parser.add_argument("label",nargs="?")
    parser.add_argument("--attempt",default="v1")
    args=parser.parse_args()
    if args.action=="train":
        training()
    else:
        benchmark(args.label,args.attempt)
