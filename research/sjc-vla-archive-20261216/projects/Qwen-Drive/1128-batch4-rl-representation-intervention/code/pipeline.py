"""Checkpoint free-generation inference and official scoring across admitted nodes."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time

from prepare import TASK, PROJECT, WORK, MAIN, SEEDS, atomic, read, write
from batch_contract import exclusive

ALLOWED = ("dlcecowzv1nijwr0", "dlc1w5979ncgqbmd")
CHUNK = 15


def settings(phase):
    rows = read(WORK/"cases.json")
    if phase == "main":
        return sorted(rows, key=lambda t:(rows[t]["query"]["log_name"],t)), sorted(read(WORK/"schemes.json")), (MAIN,)
    picks = read(WORK/"ranked.json")["selected"]
    assert len(set(picks))==16
    return sorted(t for t in rows if rows[t]["split"]=="TRAIN"), picks, tuple(s for s in SEEDS if s!=MAIN)


def coord(phase,tokens,names):
    root=WORK/phase
    chunks=[names[i:i+CHUNK] for i in range(0,len(names),CHUNK)]
    return root, [(t,i,chunk) for t in tokens for i,chunk in enumerate(chunks)]


@contextmanager
def try_lock(path):
    held = False
    try:
        with exclusive(path):
            held = True
            yield True
    except BlockingIOError:
        if held:
            raise
        yield False


def predictions(root,t,i):
    return root/"predictions"/t/f"{i:03d}.jsonl.gz"


def scores(root,t,i):
    return root/"scores"/t/f"{i:03d}.json"


def publish(path, rows):
    with atomic(path) as tmp, gzip.open(tmp,"wt",compresslevel=2) as stream:
        for row in rows:
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")


def gpu_worker(phase,lane,lanes):
    from infer import Runner
    cases=read(WORK/"cases.json")
    tokens,names,seeds=settings(phase)
    root, layout=coord(phase,tokens,names)
    by_token={}
    for t,i,candidate in layout:
        by_token.setdefault(t,[]).append((i,candidate))
    order=tokens[lane::lanes]+[t for i,t in enumerate(tokens) if i%lanes!=lane]
    runner=None
    pass_number=0
    own=0
    start=time.monotonic()
    while True:
        missing=False
        for t in order:
            layout=by_token[t]
            if all(predictions(root,t,i).exists() for i,_ in layout):
                continue
            missing=True
            # All lanes take their own slices before stealing a pending scene.
            if pass_number==0 and t not in tokens[lane::lanes]:
                continue
            with try_lock(root/"gpu-lock"/f"{t}.lock") as locked:
                todo=[(i,batch) for i,batch in layout if not predictions(root,t,i).exists()]
                if not locked or not todo:
                    continue
                if runner is None:
                    runner=Runner()
                case=cases[t]
                inputs=runner.scene(case)
                with runner.visit():
                    for i,batch in todo:
                        rows=[runner.run(inputs,case,name,seeds) for name in batch]
                        if phase!="main":
                            check_tokens(t, rows)
                        publish(predictions(root,t,i),rows)
                        own+=len(rows)
                print(phase,lane,t,own,round(time.monotonic()-start,1),flush=True)
        pass_number+=1
        if not missing:
            return
        time.sleep(2)


def check_tokens(token, rows):
    names=sorted(read(WORK/"schemes.json"))
    lookup={r["scheme"]:r["turn"] for r in rows}
    numbers={names.index(name)//CHUNK for name in lookup}
    matched=set()
    for i in numbers:
        with gzip.open(predictions(WORK/"main",token,i),"rt") as stream:
            for line in stream:
                old=json.loads(line)
                if old["scheme"] in lookup:
                    assert lookup[old["scheme"]]==old["turn"],(token,old["scheme"])
                    matched.add(old["scheme"])
    assert matched==lookup.keys()


def cpu_init():
    global CASES
    from score_campaign import runtime
    CASES=read(WORK/"cases.json")
    runtime()


def cpu_score(root,t,i,candidates,seeds):
    from score_campaign import score_case
    path=scores(root,t,i)
    with try_lock(root/"cpu-lock"/t/f"{i:03d}.lock") as locked:
        if not locked or path.exists():
            return
        with gzip.open(predictions(root,t,i),"rt") as stream:
            rows=[json.loads(s) for s in stream]
        assert [r["scheme"] for r in rows]==candidates
        output={}
        case=CASES[t]
        for row in rows:
            assert set(row["plans"])=={str(s) for s in seeds}
            output[row["scheme"]]={str(s):score_case(case,row["plans"][str(s)]) for s in seeds}
        write(path,output)


def get_done(path):
    return {(p.parent.name,int(p.stem.partition(".")[0])) for p in path.glob("*/*") if p.name[0].isdigit()}


def launch(phase,mode):
    node=os.environ["COMPUTE_POOL_NODE"]
    assert node.split("-master-")[0] in ALLOWED,node
    devices=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(set(devices))==16
    assert Path("/usr/local/PPU_SDK/CUDA_SDK/targets/x86_64-linux/lib/libcudart.so.12.9.37").is_file()
    if mode!="gate" and (WORK/phase/"acceptance.json").exists():
        return
    gate_dir=f"gate-{node}"
    perform_gate(devices, gate_dir)
    if mode=="gate":
        return
    tokens,names,seeds=settings(phase)
    root, layout=coord(phase,tokens,names)
    expected={(t,i) for t,i,_ in layout}
    candidates={(t,i):batch for t,i,batch in layout}
    workers=[]
    pending={}
    sys.path.insert(0,str(PROJECT.parent/"compute-pool"))
    from poollib.monitor import progress
    per_card=int(os.getenv("BATCH4_LANES","4"))
    shard=node if mode=="primary" else node+"-added"
    with ProcessPoolExecutor(32,mp_context=mp.get_context("spawn"),initializer=cpu_init) as cpu:
        try:
            for rank,device in enumerate(devices*per_card):
                log=root/"workers"/shard/f"{rank:02}.log"
                log.parent.mkdir(parents=True,exist_ok=True)
                with log.open("a") as stream:
                    p=subprocess.Popen([sys.executable,"-B",__file__,"gpu",phase,str(rank),str(16*per_card)],
                                       env=os.environ|{"CUDA_VISIBLE_DEVICES":device},stdout=stream,
                                       stderr=subprocess.STDOUT)
                workers.append(p)
            start=time.monotonic()
            while True:
                for key,future in list(pending.items()):
                    if future.done():
                        future.result()
                        del pending[key]
                done=get_done(root/"scores")
                inferred=get_done(root/"predictions")
                assert done<=inferred<=expected
                n=sum(len(candidates[key])*len(seeds) for key in done)
                total=len(tokens)*len(names)*len(seeds)
                metrics={"scored":n,"total":total,"generated":sum(len(candidates[key])*len(seeds) for key in inferred),
                         "seconds":time.monotonic()-start, "node":node,"phase":phase,"unix":time.time()}
                write(root/f"live-{node}.json",metrics)
                progress(n,total,phase)
                if failed:=[(i,p.returncode) for i,p in enumerate(workers) if p.poll() not in (None,0)]:
                    raise RuntimeError(f"Failed GPU workers {failed}; see {root}/workers/{shard}")
                if done==expected and not pending:
                    break
                if all(p.poll() is not None for p in workers) and inferred!=expected:
                    raise RuntimeError("Workers exited with missing inference")
                todo=sorted(inferred-done-pending.keys())
                for t,i in todo[:max(0,64-len(pending))]:
                    pending[t,i]=cpu.submit(cpu_score,root,t,i,candidates[t,i],seeds)
                time.sleep(4)
        finally:
            for p in workers:
                if p.poll() is None:
                    p.terminate()
            for p in workers:
                p.wait()
    from summarize import finish
    with exclusive(root/"finish.lock",wait=True):
        if not (root/"acceptance.json").exists():
            finish(phase)


def perform_gate(devices, directory):
    root=WORK/directory
    if (root/"acceptance.json").exists():
        return
    root.mkdir(exist_ok=True)
    workers=[]
    try:
        lanes=int(os.getenv("BATCH4_LANES","4"))
        for rank,device in enumerate(devices*lanes):
            with (root/f"rank-{rank}.log").open("a") as stream:
                workers.append(subprocess.Popen([sys.executable,"-B",str(TASK/"code/smoke.py"),str(rank),directory],
                    env=os.environ|{"CUDA_VISIBLE_DEVICES":device},stdout=stream,stderr=subprocess.STDOUT))
        if failed:=[i for i,p in enumerate(workers) if p.wait()!=0]:
            raise RuntimeError(f"Gate mismatch on ranks {failed}; see {root}")
        assert all(read(root/f"rank-{i}.json")["status"]=="accepted" for i in range(16*lanes))
        write(root/"acceptance.json",{"status":"accepted","cards":16,"lanes_per_card":lanes,"case_and_intervention_parity":True})
    finally:
        for p in workers:
            if p.poll() is None:
                p.terminate()
            p.wait()


if __name__=="__main__":
    mode,phase,*args=sys.argv[1:]
    if mode=="gpu":
        gpu_worker(phase,*map(int,args))
    else:
        launch(phase,mode)
