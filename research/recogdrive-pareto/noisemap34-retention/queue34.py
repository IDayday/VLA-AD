"""Independent local dispatcher. One coordinator per allocation, shared OUT34.
Jobs are selected only by dependency completion and assigned resources.
"""
import argparse
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import subprocess
import time
from engine34 import put, root, ckpt


@dataclass
class Job:
    name: str
    kind: str
    cmd: list
    needs: tuple
    lane: str


def slots(a):
    g=[x.split(",") for x in a.train_slots.split(";") if x]
    singles=[x for x in a.devices.split(",") if x]
    flat=singles+[i for t in g for i in t]
    if len(flat)!=len(set(flat)) or any(not x or x.strip()!=x for x in flat):
        raise ValueError("use disjoint explicit device IDs")
    if any(len(t) not in (1,2,4,8,16) for t in g):
        raise ValueError("bad train slot")
    return g,singles


@dataclass(frozen=True)
class Missing:
    """An unbound input is a scheduling dependency, never a filesystem path."""
    key: str

    def __truediv__(self, part):
        return self

    def exists(self):
        return False


def jobs(a):
    from panels import root as old_root

    def origin(node):
        key="OUT32_"+node.upper()
        if not (os.environ.get(key) or os.environ.get("RUNTIME32")):
            return Missing(key)
        return old_root(node)

    def weight(arm,e,seed):
        if arm in ("G1","G2"):
            return ckpt(arm,e,seed)
        side=origin("b" if arm in ("E","G0") else "a")
        return side if isinstance(side,Missing) else ckpt(arm,e,seed)

    def required(kind):
        if kind=="prepare" and not os.environ.get("CF34_PAIRS"):
            return ()
        keys=["P1"]
        if kind not in ("inputs","join","merge"):
            keys.extend(["BANK_ROOT","METRIC_ROOT","NUPLAN_MAPS_ROOT"])
            if os.environ.get("FEATURE_FORMAT")=="token":
                keys.extend(["NAV8","TRAIN_FEATURES"])
            else:
                keys.append("FEATURE_LOCAL")
        if kind in ("train","reference","grad"):
            keys.append("D0_CKPT")
        return tuple(Missing(k) for k in keys if not os.environ.get(k))
    seed=a.seed
    top=root()
    base=top/f"private/seed{seed}"
    bank=top/"private/reference/frozen.npz"
    state=top/"private/tasks"
    j=[]
    def add(name,kind,cmd,*needs,lane="device"):
        j.append(Job(name,kind,[str(x) for x in cmd],tuple(needs)+required(kind),lane))
    pairs=os.environ.get("CF34_PAIRS","")
    inputs=["--pairs",pairs] if pairs else []
    cf_ready=top/"public/counterfactual/witness.json"
    add("cf-input" if pairs and Path(pairs).is_file() else "cf-missing","prepare",inputs,lane="cpu")
    add("reference-input","inputs",["--shards",a.shards],lane="cpu")
    for i in range(a.shards):
        add(f"reference-{a.shards}-{i}","reference",
            ["--shard",i,"--shards",a.shards,"--workers",a.workers],state/"reference-input.done")
    add(f"merge-{a.shards}","merge",["--shards",a.shards],
        *[state/f"reference-{a.shards}-{i}.done" for i in range(a.shards)],lane="cpu")
    arms=["G1","G2"] if seed==901931 else ["G0","G1","G2"]
    for arm in arms:
        add(f"{seed}-{arm}","train",["--arm",arm,"--seed",seed,"--workers",a.workers],
            *([] if arm=="G0" else [bank]),lane="train")
    def reference(panel):
        return origin("a")/"evaluation"/panel/"D0"/"epoch00"
    def model(arm,e,panel="dev",grad=False,cf=False):
        s=901931 if not arm.startswith("G") else seed
        w=weight(arm,e,s)
        common=["--seed",s,"--epoch",e]
        tag=f"s{s}-{arm}-e{e:02}"
        if grad:
            # D0 gradients use D0-200 directly, not the inference snapshot.
            add("grad-"+tag,"grad",["--arm",arm,*common,"--workers",a.workers],
                *([] if arm=="D0" else [w]))
        if cf and pairs and Path(pairs).is_file():
            add("cf-"+tag,"cf",[*inputs,"--model",arm,*common,"--checkpoint",w],
                w,state/"cf-input.done",cf_ready)
        arg=["--panel",panel,"--arm",arm,*common,"--ckpt",w,"--workers",a.workers]
        name=f"probe-{panel}-{tag}"
        add(name,"probe",arg,w,reference(panel)/"scores.npz")
        if arm!="D0":
            if arm.startswith("G"):
                old=base/f"evaluation/{panel}/{arm}/epoch{e:02}/scores.npz"
            else:
                old=origin("a" if arm=="F" else "b")/f"evaluation/{panel}/{arm}/epoch{e:02}/scores.npz"
            add("link-"+name,"join",[*arg,"--link-old"],state/(name+".done"),old,lane="cpu")
    model("D0",0,grad=True,cf=True)
    for e in (15,20):
        for arm in ("E","F"):
            model(arm,e,grad=True,cf=True)
    for arm in ("E","F"):
        for e in (5,10):
            w=weight(arm,e,seed)
            add(f"grad-s901931-{arm}-e{e:02}","grad",
                ["--arm",arm,"--epoch",e,"--workers",a.workers],w)
    for e in range(1,21):
        for arm in arms:
            w=ckpt(arm,e,seed)
            for panel in (["dev","extra"] if e==20 else ["dev"]):
                name=f"eval-{panel}-s{seed}-{arm}-e{e:02}"
                args=["--ckpt",w,"--panel",panel,"--workers",a.workers,
                      "--blocked-by",reference(panel),"--out",base/f"evaluation/{panel}/{arm}/epoch{e:02}"]
                if e%5==0:
                    args.append("--forced")
                add(name,"eval",args,w,reference(panel)/"scores.npz")
            if e in (5,10,15,20):
                model(arm,e,grad=True,cf=(e==20))
    # Additional panel never enters adaptation or early checkpoint selection.
    model("D0",0,"extra")
    for arm in ["E","F"]+arms:
        model(arm,20,"extra")
    # Start high-priority probes immediately alongside reference shards.
    early=["cf-input","cf-missing","reference-input","probe-dev-s901931-D0-e00",
           "reference-"+str(a.shards)+"-0","probe-dev-s901931-E-e15",
           "probe-dev-s901931-F-e15","grad-s901931-D0-e00"]
    return sorted(j,key=lambda item:early.index(item.name) if item.name in early else len(early))


def dispatch(a):
    train,devices=slots(a)
    jobspec=jobs(a)
    state=root()/"private/tasks"
    state.mkdir(parents=True,exist_ok=True)
    active={}
    failed={}
    attempts={}
    retry_at={}
    # One lock per logical job on a shared filesystem. Handles are inherited
    # by the child so a lost coordinator cannot immediately duplicate jobs.
    def mark(name):
        return state/(name+".done")
    def choose(job):
        occupied={x for proc,hold,used in active.values() for x in used}
        if job.lane=="cpu":
            return [] if sum(not used for _,_,used in active.values())<a.cpu else None
        free=[group for group in train if not occupied.intersection(group)]
        if job.lane=="train":
            return free[0] if free else None
        if mark(job.name).with_suffix(".decode").exists():
            return [] if sum(not used for _,_,used in active.values())<a.cpu else None
        available=[x for x in devices if x not in occupied]
        # In the absence of dedicated single devices let idle train slots
        # serve probes, references and evaluation between long training jobs.
        if not devices or (job.kind=="reference" and not (root()/"private/reference/frozen.npz").exists()):
            available.extend(x for group in train for x in group if x not in occupied)
        return available[:1] or None
    while True:
        for name,(proc,lock,used) in list(active.items()):
            rc=proc.poll()
            if rc is None:
                continue
            if rc==0:
                mark(name).touch()
            elif rc==75 and name.startswith("probe-"):
                mark(name).with_suffix(".decode").touch()
            elif rc==75 and name.endswith(("-G0","-G1","-G2")):
                pass
            else:
                failed[name]=rc
                attempts[name]=attempts.get(name,0)+1
                retry_at[name]=time.monotonic()+min(300,60*attempts[name])
            lock.close()
            del active[name]
        todo=[j for j in jobspec if not mark(j.name).exists()]
        for job in todo:
            n=job.name
            if n in failed:
                if time.monotonic()<retry_at[n]:
                    continue
                del failed[n]
            if n in active or not all(path.exists() for path in job.needs):
                continue
            kind,args=job.kind,job.cmd
            if kind=="probe" and mark(n).with_suffix(".decode").exists():
                panel=args[1]
                if not mark(f"probe-{panel}-s901931-D0-e00").exists():
                    continue
                kind,args="join",args+["--aggregate-only"]
            slot=choose(job)
            if slot is None:
                continue
            lock=(state/(n+".lock")).open("a")
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            if mark(n).exists():
                lock.close()
                continue
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=",".join(slot),GPUS=str(len(slot)))
            for key in ("HIP_VISIBLE_DEVICES","ROCR_VISIBLE_DEVICES"):
                if key in os.environ:
                    env[key]=env["CUDA_VISIBLE_DEVICES"]
            with (state/(n+".log")).open("ab") as log:
                proc=subprocess.Popen(["bash","run.sh",kind]+args,stdout=log,stderr=subprocess.STDOUT,
                                      pass_fds=(lock.fileno(),),env=env)
            active[n]=(proc,lock,slot)
        waiting={}
        for job in todo:
            for need in job.needs:
                if isinstance(need,Missing):
                    waiting.setdefault(need.key,[]).append(job.name)
        status=dict(seed=a.seed,worker=a.worker,shards=a.shards,
                    waiting_inputs=sorted(waiting),
                    completed=[j.name for j in jobspec if mark(j.name).exists()],
                    running_here=sorted(active),failed_here=failed,retry_attempts=attempts,
                    pending=[j.name for j in todo if j.name not in active and j.name not in failed])
        put(root()/f"public/status/{a.worker}.json",status)
        if not active and (not todo or not a.follow):
            return int(bool(failed))
        time.sleep(20 if a.follow else 3)


def main():
    import re
    p=argparse.ArgumentParser()
    p.add_argument("--worker",required=True)
    p.add_argument("--train-slots",default="")
    p.add_argument("--devices",default="")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--cpu",type=int,default=2)
    p.add_argument("--seed",type=int,default=901931)
    p.add_argument("--shards",type=int,default=8)
    p.add_argument("--follow",action="store_true")
    a=p.parse_args()
    if a.seed!=901931 or a.shards!=8:
        p.error("R34 uses seed 901931 and eight reference shards")
    if min(a.workers,a.cpu,a.shards)<1 or not re.fullmatch("[a-zA-Z0-9_-]+",a.worker):
        p.error("invalid worker or allocation")
    return dispatch(a)


if __name__=="__main__":
    raise SystemExit(main())
