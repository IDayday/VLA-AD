"""An acyclic queue. One reservation per caller. No worker reads an outcome for scheduling."""
from dataclasses import dataclass
import fcntl
import argparse
import os
from pathlib import Path
import sys
import subprocess
import time
import json

FIRST = 901931
SECOND = 902381
CORE = ("C9","C7","C3","C5","C0","C16","C17")
MORE = ("C13","C14","C15","C12","C6","C2","C4","C10","C1","C11","C8")
REPEAT = ("C9","C7","C3","C5","C16")

def root():
    return Path(os.environ["OUT38"])

@dataclass(frozen=True)
class Job:
    role: str
    name: str
    cmd: tuple
    needs: tuple = ()
    report: str = ""

def online(kind,seed,arm,e,workers,micro):
    key = f"s{seed}-{arm}"
    name = f"{kind}-{key}-{e}"
    cmd = ("--arm",arm,"--seed",str(seed),"--epoch",str(e),"--workers",str(workers))
    if kind=="train":
        needs = (f"train-{key}-{e-1}",) if e>1 else ()
        if seed==SECOND and e==1:
            needs += first_seed_events()
        cmd = ("train38.py",*cmd,"--microbatch",str(micro))
    else:
        needs = (f"train-{key}-{e}",f"{kind}-s{FIRST}-A10-0") if e else ()
        cmd = ("eval38.py",*cmd,"--panel",kind)
    return Job("online",name,cmd,needs,f"online/s{seed}/{arm}/{kind}{e:02}.json.gz")

def first_seed_events():
    """User scheduling priority: finish seed one, including its evaluations."""
    return (f"dev-s{FIRST}-A10-0",f"extra-s{FIRST}-A10-0") + tuple(
        f"{kind}-s{FIRST}-{arm}-{epoch}"
        for arm in CORE+MORE for epoch in range(1,6) for kind in ("train","dev")
    ) + tuple(f"extra-s{FIRST}-{arm}-5" for arm in CORE+MORE)

def seed_ready(seed):
    return seed!=SECOND or all(map(done,first_seed_events()))

def jobs(workers=4,micro=4):
    frozen = []
    for part in ("cal","rep"):
        for shard in ("0","1"):
            for model in ("A10","A20","D0"):
                q = (model,part,shard)
                tag = "-".join(q)
                label = ".".join(q)+".json.gz"
                for stage in ("comfort","fast"):
                    yield Job("cpu",stage+"-"+tag,("cache38.py",stage,*q),(),"cache/"+stage+"."+label)
                frozen.append(Job("frozen","sample-"+tag,("freeze38.py",*q,str(workers))))
                frozen.append(Job("frozen","export-"+tag,("export38.py",*q),("sample-"+tag,),"frozen/"+label))
    # Mix short frozen tasks with independent training starts. No global evaluation barrier.
    yield from frozen[:4]
    yield online("dev",FIRST,"A10",0,workers,micro)
    yield online("extra",FIRST,"A10",0,workers,micro)
    for i,(seed,arms) in enumerate(((FIRST,CORE),(FIRST,MORE),(SECOND,REPEAT))):
        for e in range(1,6):
            for arm in arms:
                yield online("train",seed,arm,e,workers,micro)
                yield online("dev",seed,arm,e,workers,micro)
                if e==5:
                    yield online("extra",seed,arm,e,workers,micro)
            if i==0 and e==1:
                yield from frozen[4:]

def event(job):
    return root()/"public/jobs"/(job+".json")

def done(job):
    return event(job).exists()

def allowed():
    for job in jobs():
        if done(job.name):
            if job.report:
                yield job.report
            yield "jobs/"+job.name+".json"
    for model in ("A10","A20","D0"):
        name = "fit/"+model+".json.gz"
        if (root()/"public"/name).exists():
            yield name

def worker(a):
    locks = root()/"private/locks"
    for folder in (locks,root()/"public/jobs"):
        folder.mkdir(exist_ok=True,parents=True)
    local = [j for j in jobs(a.workers,a.microbatch) if a.role==j.role or
             (a.role=="device" and j.role in ("online","frozen"))]
    failures = set()
    # Revisit eval jobs that become ready while peers are training.
    while True:
        if (root()/"YIELD").exists():
            return 75
        launched = False
        for job in local:
            name = job.name
            if name in failures or done(name) or not all(map(done,job.needs)):
                continue
            with (locks/name).open("a") as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if done(name):
                    continue
                print("RUN",name,flush=True)
                start = time.monotonic()
                owned = [lock.fileno()]
                if os.environ.get("R38_SLOT_LOCK_FD"):
                    owned.append(int(os.environ["R38_SLOT_LOCK_FD"]))
                rc = subprocess.run([sys.executable,"-Bu",*job.cmd],pass_fds=tuple(owned)).returncode
                if rc==75:
                    return 75
                if rc:
                    failures.add(name)
                    print("TECHNICAL",name,rc,flush=True)
                    continue
                dest = event(name)
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(dict(job=name,completed=True,
                        seconds_last_invocation=round(time.monotonic()-start,3)))+"\n")
                tmp.replace(dest)
                print("DONE",name,flush=True)
                launched = True
                break
        if not launched:
            print("NO_READY_TASK",a.role,sorted(failures),flush=True)
            return int(bool(failures))

def status():
    for role in ("cpu","frozen","online"):
        block = [j for j in jobs() if j.role==role]
        print(role,sum(done(j.name) for j in block),"/",len(block))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("role",choices=("cpu","device","frozen","online","status"))
    p.add_argument("--workers",type=int,choices=range(1,33),default=4)
    p.add_argument("--microbatch",type=int,choices=(1,2,4,8,16),default=4)
    a=p.parse_args()
    return status() if a.role=="status" else worker(a)

if __name__=="__main__":
    sys.exit(main())
