"""Version only unclaimed B23 feedback after its own approved parity gate."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import time

from dispatch_workflows_v2 import CODE, ROOT, POOL, TASKS, read, ref, save, stamp

QUEUE=TASKS.parent
NODES=ROOT/"resources/NODE_PREFLIGHT_V2.json"
OLD_ALLOWLIST=("average_k32","ward_k32","gmm_k32","dbscan_k11",
               "dbscan_match_all_k11","dbscan_match_retained_k11","ward_k48")


def attempted(task):
    return (QUEUE/"claims"/task).exists() or (QUEUE/"results"/(task+".json")).exists()


def owned_nodes():
    requested={r["node"] for r in read(NODES)["rows"]}
    live=set()
    for path in (QUEUE/"bindings").glob("*.json"):
        row=read(path)
        if row.get("status")!="BOUND":
            continue
        name=row["node"]
        heart=QUEUE/"nodes"/name/"LIVE.json"
        if not heart.exists():
            if name in requested:
                return None
            continue
        heartbeat=read(heart)
        age=time.time()-datetime.fromisoformat(heartbeat["time"]).timestamp()
        if heartbeat["status"]=="STOPPED":
            continue
        if name in requested or age<3600:
            if age>120:
                return None
            live.add(name)
    if live != requested:
        return None
    return sorted(requested)


def old_formals(bank):
    result=[]
    for path in TASKS.glob(f"b23_s0_{bank}_*.json"):
        if "_selected_ops_" in path.stem or attempted(path.stem):
            continue
        d=read(path)
        argv=d["argv"]
        if not (argv[3].endswith(("s0_feedback_v2.py","s0_feedback_v3.py")) and
                "--mode" in argv and argv[argv.index("--mode")+1]=="formal"):
            continue
        if any(r["status"]=="FAILED" for r in d["requires_status"]):
            continue
        result.append((path,d))
    return result


def await_new_cycles(nodes, retired_at):
    # A heartbeat at the end of a worker loop follows queue scanning and
    # claims. Four distinct heartbeats also cover intra-loop launch reports.
    observed={n:set() for n in nodes}
    deadline=time.monotonic()+160
    while time.monotonic()<deadline:
        for node in nodes:
            p=QUEUE/"nodes"/node/"LIVE.json"
            d=read(p)
            t=datetime.fromisoformat(d["time"]).timestamp()
            if t>retired_at:
                observed[node].add(d["time"])
        if all(len(a)>=4 for a in observed.values()):
            return True
        time.sleep(4)
    return False


def resolve(path):
    return str(path).replace("{workspace}",str(ROOT.parent.parent))


def clone(task, new_id, replaced, switched, proof, gate_id):
    r=task["resources"]
    argv=list(task["argv"])
    source_codes=list(task["code_files"])
    after=[replaced.get(i,i) for i in task["after"]]
    requirements=list(task["requires_status"])
    if switched:
        argv[3]=str(CODE/"s0_feedback_candidate_batch_v1.py")
        source_codes += [str(CODE/"candidate_batch.py"),str(proof)]
        after.extend([gate_id])
        requirements.append(dict(path=str(proof),status="PASS_B23_BANK_MICROBATCH"))
    cmd=[str(POOL/"bin/pool"),"submit","--id",new_id,"--group",task["group"],
         "--priority",str(task["priority"]),"--gpus",str(r["gpus"]),"--cpus",str(r["cpus"]),
         "--mem-gb",str(r["memory_gb"]),"--cwd",resolve(task["cwd"]),
         "--stall-seconds",str(task["stall_seconds"]),"--timeout-seconds",str(task["timeout_seconds"])]
    if task["exclusive"]:
        cmd.append("--exclusive")
    if not task["allow_idle_fill"]:
        cmd.append("--no-fill")
    for dep in dict.fromkeys(after):
        cmd+=["--after",dep]
    for need in requirements:
        cmd+=["--require-status",resolve(need["path"])+"="+need["status"]]
    for key,value in task["labels"].items():
        cmd+=["--label",f"{key}={value}"]
    for key,value in task["environment"].items():
        cmd+=["--env",f"{key}={value}"]
    for path in task["required_paths"]:
        cmd+=["--require-path",resolve(path)]
    for path in dict.fromkeys(source_codes):
        cmd+=["--code",resolve(path)]
    cmd+=["--",*argv]
    path=TASKS/(new_id+".json")
    if not path.exists():
        subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)


def main(bank):
    assert bank in OLD_ALLOWLIST
    proof=ROOT/"engineering/bank_microbatch_v2"/bank/"COMPLETE.json"
    result=read(proof)
    folder=ROOT/"resources"/"feedback_batch_revisions_v2"/bank
    folder.mkdir(parents=True,exist_ok=True)
    end=folder/"COMPLETE.json"
    if end.is_file():
        return
    state=folder/"PLAN.json"
    retirement=QUEUE/"archive"/("b23_batched_"+bank+"_v1")
    retirement.mkdir(exist_ok=True)
    gate_id=f"b23_microbatch_check_{bank}_v2"
    if not state.exists():
        if result["status"] != "PASS_B23_BANK_MICROBATCH":
            save(end,dict(status="B23_NO_TASKS_SWITCHED",decision="bank_parity_failed",gate=ref(proof)))
            return
        reserve=folder/"RETIREMENT_ATTEMPT.json"
        nodes=owned_nodes()
        candidates=old_formals(bank) if nodes else []
        if not reserve.exists():
            if not candidates:
                save(end,dict(status="B23_NO_TASKS_SWITCHED",
                             decision="already_claimed_or_node_scope_changed",gate=ref(proof)))
                return
            save(reserve,dict(status="B23_RETIREMENT_ATTEMPT",
                              nodes=nodes, specs={p.stem:d for p,d in candidates},time=stamp()))
        reserved=read(reserve)
        moved={}
        for name,d in reserved["specs"].items():
            source=TASKS/(name+".json")
            target=retirement/source.name
            if target.exists():
                assert not source.exists()
                moved[name]=d
            elif nodes==reserved["nodes"] and not attempted(name):
                source.rename(target)
                moved[name]=d
        reference=time.time()
        active=False
        try:
            active=(bool(moved) and nodes==reserved["nodes"] and
                    await_new_cycles(nodes,reference) and owned_nodes()==nodes)
        finally:
            touched={}
            for task,d in moved.items():
                if not active or attempted(task):
                    old=retirement/(task+".json")
                    assert not (TASKS/old.name).exists()
                    old.rename(TASKS/old.name)
                else:
                    touched[task]=d
        if not touched:
            save(end,dict(status="B23_NO_TASKS_SWITCHED",
                         decision="no_clear_unclaimed_tasks_after_worker_cycles",gate=ref(proof)))
            return
        shapes=touched.copy()
        # Retain the originals and version the dependent graph transitively.
        saved_specs={p.stem:read(p) for p in TASKS.glob("b23_*.json")}
        while True:
            dependent={k:s for k,s in saved_specs.items()
                       if k not in shapes and any(dep in shapes for dep in s["after"])}
            if not dependent:
                break
            assert all(not attempted(k) for k in dependent)
            shapes.update(dependent)
        targets={k:k+"_mb2" for k in shapes}
        save(state,dict(status="B23_BATCH_REVISION_STAGED",time=stamp(),paired_gate=ref(proof),
             map=targets,retired_feedback_roots=list(touched),specs=shapes,
             unclaimed_confirmed_by_all_worker_heartbeats=True))
    plan=read(state)
    accepted=plan["retired_feedback_roots"]
    for old,task in plan["specs"].items():
        path=TASKS/(old+".json")
        assert not attempted(old)
        if path.exists():
            assert not (retirement/path.name).exists()
            path.rename(retirement/path.name)
    for old,task in plan["specs"].items():
        clone(task,plan["map"][old],plan["map"],old in accepted,proof,gate_id)
    save(end,dict(status="ACTIVE_B23_MICROBATCH_REVISION",time=stamp(),gate=ref(proof),
         replaced_formal_shards=accepted,task_id_map=plan["map"],
         untouched_running_jobs=True,retained_source_manifests=str(retirement),
         fixed_scientific_dag_preserved=True))
    print(bank,len(accepted),"unclaimed shards switched to checked microbatch",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("bank")
    main(p.parse_args().bank)
