"""Optional node supervisor for an explicitly assigned list of single-device slots.
No discovery, reservation, preemption or old-service control. No outcome parsing.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import time
from queue38 import root

def process(role,slot,cmd):
    env = os.environ.copy()
    if role=="device":
        env["CUDA_VISIBLE_DEVICES"] = slot
        for name in ("ROCR_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES"):
            if name in env:
                env[name]=slot
    retry = 0
    while not (root()/"YIELD").exists():
        rc = subprocess.run(["bash","run.sh",role,*cmd],env=env).returncode
        if not rc:
            return 0
        if rc==75:
            time.sleep(2)
            continue
        retry += 1
        if retry>2:
            return 1
        time.sleep(45)
    return 75

def main():
    os.umask(0o077)
    os.chdir(Path(__file__).resolve().parent)
    p = argparse.ArgumentParser()
    p.add_argument("--devices",default="",help="only already assigned physical device IDs")
    p.add_argument("--cpu",type=int,default=0,choices=range(13))
    p.add_argument("--workers",type=int,choices=range(1,33),default=4)
    p.add_argument("--microbatch",type=int,choices=(1,2,4,8,16),default=4)
    args=p.parse_args()
    devices=[s.strip() for s in args.devices.split(",") if s.strip()]
    if len(set(devices))!=len(devices) or not (devices or args.cpu):
        p.error("assign distinct slots or CPU workers")
    cmd=["--workers",str(args.workers),"--microbatch",str(args.microbatch)]
    tasks=[("cpu",str(i)) for i in range(args.cpu)]+[("device",s) for s in devices]
    with ThreadPoolExecutor(len(tasks)) as pool:
        futures=[pool.submit(process,r,s,cmd) for r,s in tasks]
        return max(f.result() for f in futures)

if __name__=="__main__":
    raise SystemExit(main())
