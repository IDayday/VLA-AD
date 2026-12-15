"""Keep feedback, training, selection and engineering cost boundaries auditable."""
import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import re

from dispatch_workflows_v2 import ROOT, read, ref, save, stamp

POOL = Path("/mnt/workspace/compute-pool/pools/main")
OBSERVER = ROOT/"resources/utilization_observer_v1"


def classify(task):
    if "_actual16_" in task or "_real16_" in task or "_gate_" in task or task.startswith("b23_node_"):
        return "engineering"
    if task.startswith(("b23_operator_","b23_refit_","b23_hierarchy_")):
        return "training_side_bank_screen"
    if task.startswith("b23_s0_"):
        return "full_S0_feedback"
    if task.startswith("b23_merge_"):
        return "S0_table_and_joint_oracle"
    if task.startswith("b23_deployment_"):
        return "deployment_measurement"
    if "_A_v" in task:
        return "A_training"
    if "_F_v" in task:
        return "F_training"
    if "preview_train_tune" in task:
        return "TRAIN_TUNE_auxiliary_preview"
    if "preview_test" in task:
        return "TEST_auxiliary_preview"
    if "tune_" in task or "_freeze_" in task:
        return "TUNE_model_selection"
    if task.startswith("b23_workflow_"):
        return "full_TRAIN_TEST_or_preparation"
    return "other"


def duration(t):
    task=t["task"]
    path=POOL/"claims"/task/"STARTED.json"
    if not path.exists():
        return None
    started=read(path)
    e=datetime.fromisoformat(t["time"]).timestamp()
    b=datetime.fromisoformat(started["time"]).timestamp()
    assert e>=b
    return e-b


def main(out, partial):
    tasks = []
    totals = defaultdict(lambda:dict(success=0,failed=0,GPU_hours=0.,wall_seconds=0.))
    for p in sorted((POOL/"results").glob("b23_*.json")):
        result=read(p)
        task=p.stem
        if not isinstance(result.get("task"), str) or result["task"]!=task:
            continue
        allocator=result.get("allocation") or {}
        n=len(allocator.get("devices",[]))
        wall=duration(result)
        if wall is None:
            continue
        status=result["status"]
        stage=classify(task)
        tasks.append(dict(task=task,node=result.get("node"),stage=stage,elapsed=wall,GPUs=n,GPU_hours=n*wall/3600,
                          receipt=ref(p),status=status))
        summary=totals[stage]
        summary["success" if status=="COMPLETE" else "failed"]+=1
        summary["GPU_hours"]+=n*wall/3600
        summary["wall_seconds"]+=wall
    slots=[]
    for p in sorted(OBSERVER.glob("*/STATE.json")):
        d=read(p)
        slots.append({key:d.get(key) for key in ("instance_id","as_of","occupied_start","average_percent","coverage_percent",
                                                "average_upper_bound_percent","GPU_hours","status")})
    save(out,dict(status="B23_WORKLOAD_COST_PROVISIONAL" if partial else "B23_WORKLOAD_COST_ACCEPTED",
       time=stamp(),records=tasks,stages=totals,per_node_platform_average=slots,
       task_wall_separate_from_overlapped_node_time=True,
       display_whole_batch_cost_not_single_workflow_cost=True,failed_engineering_retained=True), replace=partial)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--partial",action="store_true")
    a=p.parse_args()
    main(a.out,a.partial)
