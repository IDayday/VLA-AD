"""Switch this R32 node at completed rolling-save boundaries.

Only PIDs running train32.py for the selected private output root are signalled.
The existing node supervisor starts the updated queue with the same output root.
No historical integrity or identity procedure is called.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import time

from queue32 import read_progress, save

p = argparse.ArgumentParser()
p.add_argument("--out",type=Path,required=True)
p.add_argument("--arms",required=True)
p.add_argument("--tag",default="initial")
a = p.parse_args()
root = a.out/"seed901931"

def processes():
    rows = []
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = path.read_bytes().decode().strip("\0").split("\0")
            rows.append((int(path.parent.name),argv))
        except (OSError,UnicodeDecodeError):
            continue
    return rows

def last_step(arm):
    dirs = sorted((root/"training"/arm/"records").glob("epoch*"))
    files = sorted(dirs[-1].glob("step*.json")) if dirs else []
    return read_progress(files[-1]).get("step",0) if files else 0

with (a.out/"handoff.lock").open("a") as own:
    fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows = processes()
    queues = [pid for pid,argv in rows if "queue32.py" in argv and
              "--out" in argv and argv[argv.index("--out")+1]==str(a.out)]
    if len(queues)!=1:
        raise RuntimeError("expected one current R32 queue owner")
    ranks = {}
    for arm in a.arms:
        dest = str(root/"training"/arm)
        pids = [pid for pid,argv in rows if argv[1:3]==["-u","train32.py"] and
                "--out" in argv and argv[argv.index("--out")+1]==dest]
        if len(pids)!=4:
            raise RuntimeError("expected four currently running ranks per arm")
        ranks[arm] = [os.getpgid(pid) for pid in pids]
    log_files = {arm:(root/"logs"/(arm+".log")).open() for arm in a.arms}
    for log in log_files.values():
        log.seek(0,2)
    state_path = a.out/("handoff-progress.json" if a.tag=="initial" else f"handoff-{a.tag}-progress.json")
    frozen = {}
    try:
        while len(frozen)<len(a.arms):
            for arm in a.arms:
                if arm in frozen:
                    continue
                saved = []
                for line in log_files[arm].readlines():
                    try:
                        item = json.loads(line)
                        if "step" in item and "sweeps" in item:
                            saved.append(int(item["step"]))
                    except (ValueError,TypeError):
                        pass
                if not saved:
                    continue
                step = saved[-1]
                folder = root/"training"/arm
                per = read_progress(folder/"config.json").get("per_epoch",1330)
                next_record = folder/"records"/f"epoch{step//per+1:02}"/f"step{step+1:06}.json"
                if next_record.exists():
                    continue
                for pgid in ranks[arm]:
                    os.killpg(pgid,signal.SIGSTOP)
                latest = last_step(arm)
                if latest!=step:
                    for pgid in ranks[arm]:
                        os.killpg(pgid,signal.SIGCONT)
                    continue
                frozen[arm] = dict(saved_step=step,last_completed_batch=latest,
                                   completed_batches_replayed=0)
                print("saved boundary",arm,step,flush=True)
                save(state_path,dict(state="waiting",arms=frozen,time=time.time()))
            time.sleep(.05)
        # Wait for already-running evaluators to finish before queue ownership changes.
        while any("/" in key for key in read_progress(root/"queue.json").get("running",{})):
            time.sleep(2)
        save(state_path,dict(state="switching",arms=frozen,time=time.time()))
        for arm in a.arms:
            for pgid in ranks[arm]:
                os.killpg(pgid,signal.SIGTERM)
                os.killpg(pgid,signal.SIGCONT)
        os.kill(queues[0],signal.SIGTERM)
        save(state_path,dict(state="old_queue_released",arms=frozen,time=time.time()))
        print("old queue released; existing supervisor owns resumption",flush=True)
    except BaseException:
        for arm in frozen:
            for pgid in ranks[arm]:
                try:
                    os.killpg(pgid,signal.SIGCONT)
                except ProcessLookupError:
                    pass
        raise
