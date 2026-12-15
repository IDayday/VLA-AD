"""Queue signed ranked-pair work on the original and admitted replacement hosts."""
import argparse
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
import fcntl
from time import sleep
import json
import os
from pathlib import Path
import subprocess
import sys

from source import COHORT, HOME, ORIGINAL, read, write

WORKSPACE=HOME.parents[1]
FACILITY=WORKSPACE/"compute-pool"
POOL=FACILITY/"bin/pool"
MAIN=FACILITY/"pools/main"
REPLACEMENT=ORIGINAL/"runtime/edge-external/dlc-dec07-production"
OPS=ORIGINAL/"records/dlc-rotation-dec07"
AOLD="dlch36bkb1sl1c3u"
BOLD="dlc1y655hnd6ohva"
NEW=("dlcxixhcbhkobgqd","dlc11yqzgrwk2fdt","dlcjguzuzzb9f98u")
CODE=HOME/"code"
ABLATIONS=("p5-r3","p4-r3","p3-r3","p6-r2","p6-r1")
HUG_PASS=HOME/"results/hugsim/c4-scale-original-b-p5-r3/smoke/complete.json"


@dataclass(frozen=True)
class Work:
    suffix: str
    start: str
    args: tuple
    inputs: tuple
    code: tuple
    gpu: int=16
    cpu: int=80
    memory: int=350
    priority: int=-45


def task_state(id, pool):
    resolved=pool/"results"/(id+".json")
    if resolved.is_file():
        return read(resolved)["status"]
    if (pool/"invalid"/(id+".json")).is_file():
        return "INVALID"
    if (pool/"claims"/id/"OWNER.json").is_file():
        return "CLAIMED"
    if (pool/"tasks"/(id+".json")).is_file():
        return "QUEUED"
    return "MISSING"


def fresh_node(path):
    for attempt in range(3):
        try:
            row=read(path)
            stamp=datetime.fromisoformat(row["time"].replace("Z","+00:00"))
            return row if (datetime.now(timezone.utc)-stamp).total_seconds()<90 else None
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            if attempt < 2:
                sleep(.08)
    return None


def available_new():
    jobs=[]
    for job in NEW:
        marker=OPS/"admission"/job/"admission-ready.json"
        if not marker.is_file():
            continue
        fresh=REPLACEMENT/"nodes"/(job+"-master-0")/"LIVE.json"
        row=fresh_node(fresh)
        if (row and read(marker)["status"]=="ADMITTED_REAL_16" and row["instance_id"]==job
                and row["status"] in ("READY_IDLE","COMPUTING")):
            jobs.append(job)
    return jobs


def submit(work, job, *, replacement):
    name="c4-dec07-"+work.suffix+(f"-new-{NEW.index(job)}" if replacement else "")
    pool=REPLACEMENT if replacement else MAIN
    if task_state(name,pool)!="MISSING":
        return name
    base=[str(POOL),"--pool",str(pool),"submit","--id",name,"--cwd",str(HOME.parent),
          "--group","c4-vla1202-dec07" if replacement else "c4-vla1202-edge",
          "--gpus",str(work.gpu),"--cpus",str(work.cpu),"--mem-gb",str(work.memory),
          "--priority",str(work.priority)]
    if replacement:
        base += ["--label","project=icml-candidate4-dec07","--require-path",str(OPS/"admission"/job/"admission-ready.json"),
                 "--require-path",f"/dev/shm/icml-candidate4-1202-dec07/{job}"]
        runner=CODE/"node_run.py"
    else:
        base += ["--require-path",f"/dev/shm/icml-candidate4-1202-edge-20261204/{job}"]
        runner=ORIGINAL/"src/edge_cluster/node.py"
    for p in work.inputs:
        base+=["--require-path",str(p)]
    for p in (runner,CODE/work.start,*(CODE/k for k in work.code)):
        base+=["--code",str(p)]
    current = str(CODE/work.start)
    base += ["--","{python}","-B",str(runner),"run"]
    if replacement:
        base += [job,current,*map(str,work.args)]
    else:
        command=["bash",current] if current.endswith(".sh") else ["{python}","-Bu",current]
        base += ["--job",job,"--",*command,*map(str,work.args)]
    result=json.loads(subprocess.check_output(base,text=True))
    write(HOME/"records"/(name+".json"),result)
    print(name,job,flush=True)
    return name


def capture(kind, phase, shard=0):
    suffix=f"capture-{kind}-{phase}"+(f"-{shard:02}" if phase=="full" else "-v2")
    smoke=HOME/f"results/simscale-capture/{kind}/smoke/complete.json"
    gate=HOME/f"results/simscale-capture/{kind}/gate/complete.json"
    markers=(COHORT/"manifest.json", smoke) if phase=="gate" else (COHORT/"manifest.json",gate)
    return Work(suffix,"capture.sh",("launch",kind,phase,"--shard",shard),markers,("capture.py","source.py"),priority=-46 if phase=="gate" else -41)


def alpa(mode, phase, shard=0):
    branch=HOME/"results/alpasim"/mode
    suffix=f"alpa-{mode}-{phase}"+(f"-{shard:02}" if phase=="full" else "")
    dest=branch/(f"shard-{shard:02}" if phase=="full" else phase)
    markers=(branch/"engineering/accepted.json",) if phase=="gate" else (branch/"gate/accepted.json",)
    work=Work(suffix,"alpa_runner.sh",(mode,phase,dest,"--shard",shard,"--shards",8,"--port",25600),
              markers,("alpa.py","alpa_driver.sh","action.py"),priority=-48 if phase=="gate" else -38)
    proof=HOME/"records/utilization/alpa-parallel-dsw/parity.json"
    if mode=="synthetic" and phase=="full" and proof.is_file():
        return replace(work,start="alpa_parallel.sh",inputs=(*markers,proof),code=(*work.code,"alpa_parallel.py"),cpu=152,memory=800)
    return work


def hug(method):
    return Work(f"hug-{method}-transfer","hug_run.py",("launch","c4-scale-original-b-"+method,"full"),
                (HUG_PASS,),("action.py",),priority=-44)


def early():
    submit(capture("features","gate"),AOLD,replacement=False)
    submit(capture("teacher","gate"),BOLD,replacement=False)
    submit(alpa("original","gate"),BOLD,replacement=False)


def next_studies():
    features=HOME/"results/simscale-capture"
    all_inputs=tuple(features/k/f"shard-{shard:02}"/"complete.json" for k in ("features","teacher") for shard in range(16))
    fit_input=HOME/"results/simscale-training/full/complete.json"
    assets=HOME/"inputs/synthetic-expanded-assets.json"
    policies=HOME/"inputs/policies"
    sim=HOME/"results/synthetic"
    training=("fit.py","capture.py","source.py","native.py","action.py")
    yield Work("scale-pack","scale_train.sh",("pack",),all_inputs,training,gpu=0,cpu=16,memory=55,priority=-35)
    yield Work("scale-fit","scale_train.sh",("fit",),(fit_input,),training,gpu=16,cpu=55,memory=350,priority=-43)
    for split in ("TEST","NAVHARD"):
        yield Work("scale-export-"+split.lower(),"nav.sh",("export",split,"--mode","synthetic","--assets",assets,"--workers",12),
                   (assets,),("native.py","action.py"),gpu=0,cpu=15,memory=45,priority=-36)
    for protocol in ("v1","v2","navhard"):
        split="NAVHARD" if protocol=="navhard" else "TEST"
        yield Work("scale-score-"+protocol,"nav.sh",("score",protocol,"--mode","synthetic","--workers",15),
                   (sim/split/"exports.json",),("native.py","nav_official.py","action.py"),gpu=0,cpu=16,memory=45,priority=-35)
    ready = tuple(policies/f"c4-scale-synthetic-{arm}-p6-r3.json" for arm in ("a","b"))
    for role, checkpoint in zip(("a","b"),ready,strict=True):
        yield Work("scale-waymo-"+role,"waymo.sh",("infer",role),(checkpoint,),("waymo.py","action.py","capture.py","source.py"),
                   gpu=0,cpu=9,memory=25,priority=-35)
        waymo_predictions=HOME/"results/waymo/synthetic/heads"/f"c4-scale-synthetic-{role}-p6-r3/dlc/predicted.json"
        yield Work("scale-waymo-score-"+role,"waymo.sh",("score",role),(waymo_predictions,),("waymo.py","action.py","capture.py","source.py"),
                   gpu=0,cpu=12,memory=30,priority=-35)
    yield Work("scale-hug-b","hug_run.py",("launch","c4-scale-synthetic-b-p6-r3","full"),(HUG_PASS,ready[1]),("action.py",),priority=-44)
    branch=HOME/"results/alpasim/synthetic"
    yield Work("alpa-synthetic-gate","alpa_runner.sh",("synthetic","gate",branch/"gate","--port",25600),
               (*ready,HOME/"results/alpasim/original/engineering/accepted.json"),("alpa.py","alpa_driver.sh","action.py"),priority=-44)
    for mode in ("original","synthetic"):
        root=HOME/"results/alpasim"/mode
        batches=(root/"gate",*(root/f"shard-{i:02}" for i in range(8)))
        yield Work("alpa-"+mode+"-aggregate","alpa_runner.sh",(mode,"aggregate",root/"aggregate","--batches",*batches),
                   tuple(p/"accepted.json" for p in batches),("alpa.py","alpa_driver.sh","action.py"),
                   gpu=0,cpu=16,memory=55,priority=-35)
    ns_code=("navsafe_scene.sh","navsafe_scene_adapter.py","alpa.py","action.py","source.py")
    ns=HOME/"runtime/edge-external/navsafe/synthetic"
    ns_adapter=ns.parent/"original/dsw-adapter-v3/accepted.json"
    yield Work("scale-navsafe-freeze","navsafe_eval.py",("prepare",),(*ready,ns_adapter),ns_code,gpu=0,cpu=4,memory=15,priority=-35)
    yield Work("scale-navsafe-gate","navsafe_eval.py",("gate","gate"),(ns/"schedule.json",),ns_code,priority=-43)
    long_code=("navsafe_eval.py",*ns_code)
    readiness=ns/"production-readiness.json"
    yield Work("scale-navsafe-gate-long","navsafe_continuation.py",("repair-gate","gate"),
               (readiness,),long_code,priority=-46)
    ns_parallel=HOME/"records/utilization/navsafe-parallel-dsw/parity.json"
    for shard in range(8):
        shard_work=Work(f"scale-navsafe-{shard:02}-long","navsafe_continuation.py",("balanced",f"shard-{shard:02}","--shard",shard),
                       (readiness,),long_code,priority=-42)
        if ns_parallel.is_file():
            shard_work=replace(shard_work,start="navsafe_parallel.py",inputs=(readiness,ns_parallel),cpu=152,memory=900)
        yield shard_work
    for shard in range(8):
        yield alpa("synthetic","full",shard)
    bins=("gate",*(f"shard-{i:02}" for i in range(8)))
    yield Work("scale-navsafe-aggregate","navsafe_eval.py",("aggregate","aggregate","--batches",*bins),
               tuple(ns/k/"accepted.json" for k in bins),ns_code,gpu=0,cpu=16,memory=45,priority=-35)


def old_hosts():
    state=read(OPS/"state.json")
    ready=[]
    for job in (AOLD,BOLD):
        d=state["cloud"].get(job,{})
        control=MAIN/"nodes"/(job+"-master-0")/"CONTROL.json"
        if d.get("status")!="Running" or not d.get("start"):
            continue
        if control.exists() and read(control).get("drain"):
            continue
        expires=datetime.fromisoformat(d["start"].replace("Z","+00:00"))+timedelta(minutes=int(d["limit_minutes"]))
        if datetime.now(timezone.utc)+timedelta(minutes=95)<expires:
            ready.append(job)
    return ready


def responsive_old_hosts(old, statuses):
    out=[]
    for job in old:
        live=MAIN/"nodes"/(job+"-master-0")/"LIVE.json"
        row=fresh_node(live)
        if row and row["instance_id"]==job and row["status"] in statuses:
            out.append(job)
    return out


def reserve_old(id):
    if task_state(id,MAIN)!="QUEUED":
        return False
    path=MAIN/"tasks"/(id+".json")
    lease=MAIN/"claims"/id
    try:
        lease.mkdir()
    except FileExistsError:
        return False
    try:
        if (MAIN/"results"/(id+".json")).exists() or not path.exists():
            return False
        archive=HOME/"records/transferred"
        archive.mkdir(exist_ok=True)
        proof=archive/path.name
        if proof.exists():
            raise ValueError("Existing transfer evidence for "+id)
        path.rename(proof)
        return True
    finally:
        lease.rmdir()


def completed(work):
    for item in work.inputs:
        if not item.is_file():
            return False
    return True


def dispatch():
    receipts=HOME/"records"
    state_path=receipts/"assignments.json"
    with (receipts/"dispatch.lock").open("a") as key:
        fcntl.flock(key,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assignments=read(state_path) if state_path.is_file() else {}
        jobs=available_new()
        old=old_hosts()
        idle_old=responsive_old_hosts(old,("READY_IDLE",))
        capture_old=responsive_old_hosts(old,("READY_IDLE","COMPUTING"))
        assignment_load={j:0 for j in jobs+old}
        for a in assignments.values():
            section=REPLACEMENT if a["new"] else MAIN
            if a["job"] in assignment_load and task_state(a["id"],section) in ("QUEUED","CLAIMED"):
                assignment_load[a["job"]]+=1
        # Reissue only unclaimed HUG jobs when a drained old worker can no longer claim.
        for i,method in enumerate(ABLATIONS):
            work=hug(method)
            origin="c4-dec07-hug-"+method
            old_job=AOLD if method in ("p5-r3","p3-r3") else BOLD
            if work.suffix in assignments or old_job in old or not jobs:
                continue
            status=task_state(origin,MAIN)
            archived=receipts/"transferred"/(origin+".json")
            if status=="QUEUED" and not reserve_old(origin):
                continue
            if status not in ("QUEUED","FAILED","LOST") and not archived.is_file():
                continue
            job=min(jobs,key=lambda j:assignment_load[j])
            newid=submit(work,job,replacement=True)
            assignments[work.suffix]={"id":newid,"job":job,"new":True}
            assignment_load[job]+=1
            write(state_path,assignments)
        for work in (capture("features","gate"),capture("teacher","gate"),alpa("original","gate")):
            status=task_state("c4-dec07-"+work.suffix,MAIN)
            if work.suffix in assignments or not jobs or not completed(work):
                continue
            if status in ("CLAIMED","COMPLETE"):
                continue
            job=min(jobs,key=lambda j:assignment_load[j])
            if assignment_load[job] >= 1:
                continue
            if status=="QUEUED" and not reserve_old("c4-dec07-"+work.suffix):
                continue
            newid=submit(work,job,replacement=True)
            assignments[work.suffix]={"id":newid,"job":job,"new":True}
            assignment_load[job]+=1
            write(state_path,assignments)
        new_queue=[]
        for shard in range(16):
            new_queue.extend([capture("features","full",shard),capture("teacher","full",shard)])
            if shard<8:
                new_queue.append(alpa("original","full",shard))
        new_queue.extend(next_studies())
        for work in new_queue:
            if not completed(work):
                continue
            prior=assignments.get(work.suffix)
            old_status=None
            if prior:
                if prior["new"] or prior["job"] in old or not jobs:
                    continue
                old_status=task_state(prior["id"],MAIN)
                handoff=receipts/"transferred"/(prior["id"]+".json")
                if old_status not in ("QUEUED","LOST") and not (old_status=="MISSING" and handoff.is_file()):
                    continue
            eligible_old=capture_old if work.suffix.startswith("capture-") else idle_old
            if prior:
                candidates=jobs
            elif work.gpu:
                candidates=jobs+[job for job in eligible_old if assignment_load[job]==0]
            else:
                candidates=jobs or old
            if not candidates:
                continue
            job=min(candidates,key=lambda j:assignment_load[j])
            replacement=job in jobs
            limit=(4 if prior else 3) if replacement else 2
            if assignment_load[job]>=limit and work.gpu:
                continue
            if old_status=="QUEUED" and not reserve_old(prior["id"]):
                continue
            issue=work if replacement else replace(work,priority=-23 if work.gpu else -46)
            ident=submit(issue,job,replacement=replacement)
            assignments[work.suffix]={"id":ident,"job":job,"new":replacement}
            assignment_load[job]+=1
            write(state_path,assignments)


def collect():
    team=WORKSPACE/"Alpamayo/1127-wod-e2e-adaptation/runtime"
    revision=(team/"waymo-revision").read_text().strip()
    wod_path=os.pathsep.join(str(path) for path in (team/"proto",team/f"waymo-open-dataset-{revision}/src"))
    subprocess.run([str(team/"cpu/bin/python"),"-B",str(CODE/"external_pairs.py")],env=dict(os.environ,PYTHONPATH=wod_path),check=True)
    subprocess.run([sys.executable,"-B",str(CODE/"paired.py")],check=True)
    subprocess.run([sys.executable,"-B",str(CODE/"report.py")],check=True)


def coordinate():
    sys.path.insert(0,str(FACILITY))
    from poollib.common import Pool
    from poollib.monitor import snapshot
    previous = None
    while True:
        try:
            subprocess.run([sys.executable,"-B",__file__,"dispatch"],check=True)
            events={}
            for base,group in ((MAIN,"c4-vla1202-edge"),(REPLACEMENT,"c4-vla1202-dec07")):
                data=snapshot(Pool(base),group,600)
                events[base.name]=[r for r in data["tasks"] if r["id"].startswith("c4-dec07-")]
            write(HOME/"records/public-task-monitor.json",{"utc":datetime.now(timezone.utc).isoformat(),"pools":events,
                                                           "admitted_new":available_new(),"old_available":old_hosts()})
            # Only refresh score-related evidence, excluding per-case work in progress.
            paths=[]
            for pattern in ("results/*/*/official/*/complete.json","results/hugsim/*/full/complete.json",
                            "results/*/*/aggregate/complete.json","runtime/edge-external/navsafe/*/aggregate/complete.json",
                            "results/simscale-capture/*/shard-*/complete.json",
                            "results/simscale-training/full/complete.json",
                            "results/waymo/**/dlc/accepted.json"):
                paths.extend(HOME.glob(pattern))
            condition=tuple(sorted((str(path),path.stat().st_mtime_ns) for path in paths))
            if condition!=previous:
                collect()
                previous=condition
        except (FileNotFoundError, OSError, ValueError, subprocess.SubprocessError) as err:
            print(type(err).__name__,str(err)[:400],flush=True)
        sleep(60)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("early","dispatch","collect","coordinate"))
    {"early":early,"dispatch":dispatch,"collect":collect,"coordinate":coordinate}[cli.parse_args().action]()
