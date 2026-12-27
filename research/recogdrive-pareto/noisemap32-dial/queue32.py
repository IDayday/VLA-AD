"""A single writer per OUT32 and seed. Never selects jobs using model scores."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from io32 import retry_io
from runtime32 import settings

ORDER = "BFDAEC"


def read_progress(path):
    def read():
        try:
            with path.open() as f:
                return json.load(f)
        except FileNotFoundError:
            return {}
    return retry_io(read)


def save(path, data):
    def write():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2)+"\n")
        tmp.replace(path)
    retry_io(write)


def layout(train, evaluate):
    slots = [s.split(",") for s in train.split(";") if s]
    evals = [s for s in evaluate.split(",") if s]
    devices = [i for slot in slots for i in slot]+evals
    if not slots or len(set(devices))!=len(devices) or "" in devices:
        raise ValueError("provide disjoint training and evaluation device groups")
    if any(len(s) not in (1,2,4,8,16) for s in slots):
        raise ValueError("each training group needs 1,2,4,8 or 16 devices")
    return slots, evals


def ready_evals(root, arms, done, active):
    for panel in ("dev","extra"):
        ref = root/"evaluation"/panel/"D0"/"epoch00"
        base = panel+"/D0/00"
        if base not in done:
            if base in active:
                continue
            for arm in arms:
                path = root/"training"/arm
                if (path/"epoch00.ckpt").exists():
                    yield base, ["eval","--panel",panel,"--out",ref,"--ckpt",
                           path/"epoch00.ckpt","--forced","--blocked-by","self"]
                    break
            continue
        if done[base] != 0:
            continue
        for epoch in (range(1,21) if panel=="dev" else (20,)):
            for arm in arms:
                job = f"{panel}/{arm}/{epoch:02}"
                if job in active or job in done:
                    continue
                train = root/"training"/arm
                state = read_progress(train/"progress.json")
                per = read_progress(train/"config.json").get("per_epoch",1330)
                if state.get("step",0) < epoch*per:
                    continue
                tag = f"epoch{epoch:02}"
                dest = root/"evaluation"/panel/arm/tag
                cmd = ["eval","--panel",panel,"--ckpt",train/(tag+".ckpt"),
                       "--out",dest,"--blocked-by",ref]
                if epoch%5 == 0:
                    cmd.append("--forced")
                yield job,cmd


def main(a):
    if os.environ.get("R32_PROFILE"):
        a.workers = int(settings()["scoring_workers_per_rank"])
    slots, dedicated = layout(a.train_slots,a.eval_devices)
    arms = list(dict.fromkeys(a.arms))
    if not arms or not set(arms).issubset(ORDER):
        raise ValueError("provide arms from ABCDEF")
    root = a.out/f"seed{a.seed}"
    (root/"logs").mkdir(parents=True,exist_ok=True)
    state = root/"queue.json"
    done = {k:v for k,v in read_progress(state).get("finished",{}).items() if v==0}
    failures = read_progress(state).get("failures",{})
    active = {}
    def record():
        save(state,dict(seed=a.seed,arms=arms,finished=done,
                        running={k:s for k,(p,s) in active.items()}, failures=failures))

    def retry_ready(key):
        return time.time() >= failures.get(key,{}).get("retry_after",0)

    def start(key,dev,cmd):
        env = dict(os.environ,CUDA_VISIBLE_DEVICES=",".join(dev),GPUS=str(len(dev)))
        log = root/"logs"/(key.replace("/","_")+".log")
        with log.open("ab") as sink:
            p = subprocess.Popen(["bash","run.sh",*map(str,cmd)],env=env,stdout=sink,
                                 stderr=subprocess.STDOUT,start_new_session=True)
        active[key]=(p,dev)
        print("started",key,dev,flush=True)
        record()

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    try:
        if not a.no_cache and "cache" not in done:
            start("cache",[],["cache","--out",root/"cache"])
        while True:
            for job,(proc,dev) in list(active.items()):
                rc = proc.poll()
                if rc is not None:
                    if rc == 0:
                        done[job] = rc
                    else:
                        attempts = failures.get(job,{}).get("attempts",0)+1
                        failures[job] = dict(attempts=attempts,returncode=rc,
                                             retry_after=time.time()+min(600,60*attempts))
                    del active[job]
                    print("exit",job,rc,flush=True)
                    record()
            if not a.no_cache and "cache" not in done and "cache" not in active and retry_ready("cache"):
                start("cache",[],["cache","--out",root/"cache"])
            used = {d for _,dev in active.values() for d in dev}
            for dev in slots:
                if used.intersection(dev):
                    continue
                pending = next((x for x in arms if x not in done and x not in active and retry_ready(x)),None)
                if pending is None:
                    break
                start(pending,dev,["train","--out",root/"training"/pending,"--arm",pending,
                                  "--seed",a.seed,"--workers",a.workers])
                used.update(dev)
            if not a.no_eval:
                # Never occupy a free training slot while a learner is queued.
                available = [x for x in dedicated if x not in used]
                if all(x in done or x in active for x in arms):
                    available += [x for slot in slots for x in slot if x not in used]
                for device in available:
                    item = next((item for item in ready_evals(root,arms,done,active)
                                 if retry_ready(item[0])),None)
                    if not item:
                        break
                    key,cmd = item
                    start(key,[device],cmd+["--workers",a.eval_workers])
            if not active and all(x in done for x in arms) and not any(k not in done for k in failures):
                break
            time.sleep(a.poll)
    finally:
        for p,dev in active.values():
            if p.poll() is None:
                try:
                    os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError:
                    pass
        record()
    return int(any(v!=0 for v in done.values()))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--train-slots",required=True,help="disjoint device sets, e.g. '0,1;2,3'")
    p.add_argument("--eval-devices",default="",help="other devices e.g. 4,5")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--eval-workers",type=int,default=4)
    p.add_argument("--arms",default=ORDER)
    p.add_argument("--seed",type=int,default=901931)
    p.add_argument("--poll",type=float,default=15.)
    p.add_argument("--no-cache",action="store_true")
    p.add_argument("--no-eval",action="store_true")
    args = p.parse_args()
    args.out=args.out.absolute()
    raise SystemExit(main(args))

