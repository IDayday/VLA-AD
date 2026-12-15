"""Submit preregistered single-node stages to the public pool with node-local admission."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from dlc_scope import MARKER
from study_common import TASK,digest,load,save

POOL=Path("/mnt/workspace/compute-pool/bin/pool")
PREFIX="icml27-driving-1201-"
SHARED=("src/study_common.py","src/dlc_scope.py")
HUG=("src/hug_dlc.py","src/hug_board.py","src/hug_candidates.py","src/hug_run.sh")
ENGINE=("src/engine_env.sh","src/engine_campaign.sh","src/engine_nuplan.py","src/engine_compare.py",
        "src/engine_policy_campaign.py","src/acquisition_trace.py")
RECEIPTS=TASK/"monitor/pool-submissions"


def stage(name):
    """Return (gpus, cpus, GiB, priority, dependencies, code, argument vector)."""
    hug=lambda *args:["{python}","-B","src/hug_dlc.py",*args]
    cpu=lambda fn,*args:["{python}","-B",fn,*args]
    table=("src/acquisition.py","src/acquisition_api.py","src/hug_truth.py","src/hug_geometry.py","src/hug_runner.py")
    choices=("src/decision_policy.py","src/hug_choice.py")
    if name=="hug-accept":
        return 16,80,480,5,(),(*HUG,"src/hug_accept.py"),hug("accept","development")
    if name=="hug-dev-controls":
        return 0,8,32,7,("hug-accept",),(*HUG,"src/hug_controls_cpu.py"),cpu("src/hug_controls_cpu.py","development","--workers","8")
    if name=="hug-dev-tables":
        return 16,80,480,6,("hug-dev-controls",),(*HUG,*table,"src/hug_native_accept.py"),hug("native_accept","development")
    if name=="hug-confirm-inputs":
        return 16,80,480,10,("hug-accept",),HUG,hug("generate","confirmation")
    if name=="hug-confirm-controls":
        return 0,12,64,12,("hug-confirm-inputs",),(*HUG,"src/hug_controls_cpu.py"),cpu("src/hug_controls_cpu.py","confirmation","--workers","12")
    if name=="hug-register":
        return 0,8,32,9,("hug-dev-tables",),(*table,*choices,"src/hug_register.py"),cpu("src/hug_register.py")
    if name=="hug-confirm-tables":
        return 16,72,448,14,("hug-register","hug-confirm-controls"),(*HUG,*table),hug("table","confirmation")
    if name=="hug-confirm-choice":
        return 16,72,448,18,("hug-confirm-tables",),(*HUG,*table,*choices),hug("choice","confirmation")
    if name=="hug-audit":
        files=(*table,*choices,"src/hug_audit.py","src/hug_prior.py","src/hug_postprocess.py","src/acquisition_lazy_decision.py")
        return 0,8,24,22,("hug-confirm-tables",),files,cpu("src/hug_postprocess.py")
    if name=="visual-prior":
        files=(*table,*choices,"src/acquisition_lazy_decision.py","src/vision_prior.py")
        return 0,4,16,23,("hug-confirm-tables",),files,cpu("src/vision_prior.py","replay")
    if name=="certificate-geometry":
        files=tuple(str(p.relative_to(TASK)) for p in sorted((TASK/"reproduction/core").glob("*.py")))
        files+=("reproduction/replay.py","reproduction/certificate_bounds.py","reproduction/CODE_SHA256.json",
                "reproduction/data/formal/manifest.json","notes/certificate-audit.md")
        return 0,12,32,23,("hug-confirm-tables",),files,["{python}","-I","-B","reproduction/certificate_bounds.py",
               "--data","data/formal","--output","results/certificate-bounds-formal.json","--workers","6"]
    if name in ("paired-reactive-0","paired-reactive-1"):
        shard=name[-1]
        files=("src/engine_env.sh","src/engine_acquire.py","src/engine_nuplan.py","src/acquisition_trace.py",
               "src/decision_policy.py","src/reactive_vla_campaign.py","src/reactive_vla_policy.py",
               "src/reactive_vla_select.py","inputs/reactive-vla/locked.json","notes/reactive-vla-paired.md")
        return 0,16,96,24,("nav-locked-infer",),files,["bash","src/engine_env.sh","src/reactive_vla_campaign.py",
               "locked","--shard",shard,"--shards","2","--workers","8"]
    if name=="cross-summary":
        files=("src/cross_summary.py","src/hug_audit.py","src/cross_acquire.py")
        return 0,4,16,23,("cross-query-replay","cross-query-live"),files,cpu("src/cross_summary.py")
    if name=="cross-progress":
        files=("src/progress_sensitivity.py","src/cross_acquire.py","src/hug_geometry.py","src/acquisition_lazy_decision.py")
        return 0,4,16,23,("cross-query-replay",),files,cpu("src/progress_sensitivity.py")
    if name in ("nusc-smoke","nusc-confirm"):
        nusc=[str(p.relative_to(TASK)) for p in (TASK/"src/nuscenes").glob("*.py") if p.name in (
              "data.py","dlc_node.py","dlc_worker.py","run_model.py")]
        nusc+=["src/nuscenes/run_model.sh","src/native/infer_qwen.py"]
        test=name=="nusc-confirm"
        return 16,80,480,(17 if test else 8),(("nusc-smoke",) if test else ("hug-accept",)),nusc,cpu("src/nuscenes/dlc_node.py","confirm" if test else "smoke")
    if name=="nusc-score":
        nusc=tuple("src/nuscenes/"+v for v in ("data.py","prepare.py","geometry.py","decisions.py","choices.py"))
        return 0,4,12,19,("nusc-confirm",),(*nusc,"src/nuscenes_grade.py"),cpu("src/nuscenes_grade.py")
    if name in ("smart-accept","smart-confirm"):
        readable=tuple("src/smart/"+f for f in ("official.py","rollout.py","token_bounds.py","formal.py",
                        "formal_pool.py","rank_smoke.py"))
        files=(*readable,"src/smart/run.sh","src/engine_nuplan.py")
        if name=="smart-accept":
            return 16,64,112,9,("hug-accept",),files,cpu("src/smart/rank_smoke.py","--output",
                   str(TASK/"results/smart/dlc-rank-smoke-r2"),"--ranks","16")
        return 16,64,112,16,("smart-accept",),files,cpu("src/smart/formal_pool.py","--protocol",
               str(TASK/"env/smart-inputs/formal-density12-protocol-r2.json"),"--output",
               str(TASK/"results/smart/formal-density12"),"--ranks","16")
    if name in ("smart-accept-r3","smart-confirm-r3"):
        files=tuple("src/smart/"+f for f in ("official.py","rollout.py","token_bounds_r3.py","formal_r3.py",
                       "formal_pool_r3.py","rank_smoke_r3.py","run.sh"))+("src/engine_nuplan.py",)
        smoke=TASK/"results/smart/dlc-rank-smoke-r3"
        if name=="smart-accept-r3":
            return 16,64,112,7,("hug-accept",),files,cpu("src/smart/rank_smoke_r3.py","--output",str(smoke),"--ranks","16")
        return 16,64,112,16,("smart-accept-r3",),files,cpu("src/smart/formal_pool_r3.py","--protocol",
               str(TASK/"env/smart-inputs/formal-density12-protocol-r3.json"),"--output",
               str(TASK/"results/smart/formal-density12-r3"),"--ranks","16","--smoke-receipt",str(smoke/"ACCEPTED.json"))
    if name.startswith("incremental-"):
        idx=name.split("-")[-1]
        if idx not in ("0","1"):raise ValueError("Invalid density shard")
        files=(*ENGINE,"src/engine_acquire.py","src/engine_incremental.py","src/engine_incremental_hybrid.py","src/engine_incremental_campaign.py")
        return 0,6,32,18,("hug-accept",),files,["bash","src/engine_env.sh","src/engine_incremental_campaign.py",
                "--manifest","inputs/engine-incremental-density12-sealed.json","--output","results/engine-incremental-formal-"+idx,
                "--shard",idx,"--shards","2","--workers","6"]
    if name in ("cross-dev","cross-dev-report","cross-confirm","cross-confirm-report"):
        test="confirm" in name
        phase="confirmation" if test else "development"
        files=tuple("src/nuscenes/"+v for v in ("cross_node.py","cross_hug.py","cross_hug.sh","cross_report.py","data.py"))
        if name.endswith("report"):
            deps=("cross-confirm","hug-confirm-tables") if test else ("cross-dev","hug-dev-tables")
            return 0,4,12,20,deps,files,cpu("src/nuscenes/cross_report.py",phase)
        return 16,96,640,18,(("cross-dev-report",) if test else ("hug-accept",)),(*files,*table),cpu("src/nuscenes/cross_node.py",phase)
    if name.startswith("cross-query-"):
        op=name[len("cross-query-"):]
        files=(*table,*choices,"src/acquisition_lazy_decision.py","src/cross_acquire.py","src/cross_query_run.sh")
        if op=="register":return 0,8,32,19,("cross-dev-report",),files,["bash","src/cross_query_run.sh","register"]
        if op=="replay":return 0,8,32,21,("cross-query-register","cross-confirm-report"),files,["bash","src/cross_query_run.sh","replay"]
        if op=="live":return 16,72,448,22,("cross-query-register","cross-confirm-report"),(*files,"src/cross_query_node.py"),cpu("src/cross_query_node.py")
        raise ValueError(op)
    if name.startswith("nav-"):
        chosen=name[4:]
        split,op=chosen.split("-")
        if split not in ("engineering","locked") or op not in ("infer","predict","score","evaluate"):
            raise ValueError("Unknown NAV test stage")
        root="results/native/"+("navtest-dlc-check" if split=="engineering" else "navtest-locked")
        manifest="inputs/native/navtest-fresh/"+split+".json"
        files=tuple("src/native/"+k for k in ("dlc_ranks.py","run_qwen.sh","archive_audit.py","infer_qwen.py","nuplan_inputs.py","score_qwen.py"))
        if op=="infer":
            deps=("hug-accept",) if split=="engineering" else ("nav-engineering-infer",)
            return 16,96,512,(12 if split=="engineering" else 19),deps,files,cpu("src/native/dlc_ranks.py","infer",manifest,root+"/inference")
        if op=="predict":
            deps=[f"nav-{split}-infer"]
            if split=="locked":deps.append("nav-engineering-score")
            return 0,4,16,13,tuple(deps),("src/nav_test_student.py","src/native/sparse_dev.py"),cpu("src/nav_test_student.py","predict",split)
        if op=="score":
            return 0,16,80,16,(f"nav-{split}-predict",),files,cpu("src/native/dlc_ranks.py","score",manifest,root+"/official","--inference",root+"/inference/infer")
        return 0,4,16,20,(f"nav-{split}-score",),("src/nav_test_student.py",),cpu("src/nav_test_student.py","evaluate",split)
    if name.startswith("engine-"):
        key=name[len("engine-"):]
        group,idx=key.rsplit("-",1)
        if group not in {"main","policy-main","stress","policy-stress","vision"} or int(idx) not in range(2):
            raise ValueError("Invalid formal nuPlan stage")
        n=2 if group.endswith("main") else 1
        if int(idx)>=n:raise ValueError("Invalid nuPlan shard")
        jobs=8 if n==2 else 4
        return 0,jobs,32,(13 if "policy" in group else 15),("hug-accept",),ENGINE,["bash","src/engine_campaign.sh",group,idx,str(n),str(jobs)]
    raise ValueError(f"Unknown study stage {name}")


def submit(name,commit):
    g,c,m,prio,deps,files,inner=stage(name)
    code=sorted(set((*SHARED,*files)))
    for f in code:
        if not (TASK/f).is_file():raise FileNotFoundError(f)
    cmd=[str(POOL),"submit","--id",PREFIX+name,"--group","icml27-driving","--gpus",str(g),"--cpus",str(c),
         "--mem-gb",str(m),"--priority",str(prio),"--cwd",str(TASK),"--require-path",str(MARKER),
         "--timeout-seconds","14400","--stall-seconds","3600",
         "--env","PYTHONDONTWRITEBYTECODE=1","--env","OMP_NUM_THREADS=1","--env","OPENBLAS_NUM_THREADS=1",
         "--env","MKL_NUM_THREADS=1","--env","PYTHONNOUSERSITE=1"]
    for d in deps:cmd.extend(("--after",PREFIX+d))
    if name=="smart-confirm":
        cmd.extend(("--require-status",str(TASK/"results/smart/dlc-rank-smoke-r2/ACCEPTED.json")+"=accepted"))
    if name=="smart-confirm-r3":
        cmd.extend(("--require-status",str(TASK/"results/smart/dlc-rank-smoke-r3/ACCEPTED.json")+"=accepted"))
    if name.startswith("paired-reactive-"):
        cmd.extend(("--require-status",str(TASK/"results/reactive-vla/smoke/rank-0-of-1.json")+"=accepted"))
    for f in code:cmd.extend(("--code",str(TASK/f)))
    cmd.extend(["--","{python}","-B","src/dlc_scope.py","run",*inner])
    record={"stage":name,"resources":{"gpus":g,"cpus":c,"mem_gib":m},"deps":list(deps),
            "marker":str(MARKER),"code":{n:digest(TASK/n) for n in code},"argv":cmd}
    if not commit:
        print(name,record["resources"],"depends",deps,flush=True)
        return
    if name.startswith("paired-reactive-"):
        smoke=load(TASK/"results/reactive-vla/smoke/rank-0-of-1.json")
        if smoke["status"]!="accepted" or len(smoke["receipts"])!=1 or any(
            record["code"].get("src/"+n)!=h for n,h in smoke["binding"]["source_sha256"].items()
        ):
            raise ValueError("The accepted real camera / reactive smoke must use exactly this native code")
    receipt=RECEIPTS/(name+".json")
    if receipt.exists():
        old=load(receipt)
        if old["request"]!=record:raise ValueError("Different code or task under existing admission ID")
        print("already submitted",name,flush=True)
        return
    done=subprocess.run(cmd,cwd=TASK,env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"},text=True,capture_output=True)
    if done.returncode:
        raise RuntimeError(done.stderr[-1700:]+done.stdout[-1000:])
    save(receipt,{"request":record,"pool_response":done.stdout.strip()},immutable=True)
    print("submitted",PREFIX+name,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit",action="store_true")
    parser.add_argument("stage",nargs="+")
    args=parser.parse_args()
    for wanted in args.stage:submit(wanted,args.submit)
