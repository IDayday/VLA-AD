"""Register and verify the full 500 ms policy comparison on the assigned DLC."""
import argparse
from pathlib import Path
import subprocess
import sys

from dec04_full_deadline import OUT as EVAL,REG
from dec04_node import OUT as EVIDENCE, MARKER, NODE, POOL, ROOT
from pack_labels import atomic_json
from residual_panel import read,sha


PREFIX="c3-1204-issued-deadline-"
DRIVER="src/dec04_full_deadline.py"
SERVICE="src/dec04_issued_deadline.py"
FOLDER=str(EVAL.relative_to(ROOT))


def definition():
    gate=read(EVAL/"DSW-CHECK.json")
    if gate["status"]!="PASS" or gate["registration"]!=sha(REG) or gate["same_measured_service"]!=sha(ROOT/SERVICE):
        raise ValueError("The DSW dispatch check does not match the proposed cluster run")
    records=[]
    def add(name,cards,cpu,mem,after,argv,files):
        records.append({"id":PREFIX+name+"-v1","cards":cards,"cpu":cpu,"mem":mem,"after":after,
                        "argv":argv,"files":files,"priority":20})
    common=[DRIVER,SERVICE,"src/dec04_interrupted_memory.py",str(REG.relative_to(ROOT))]
    add("gate",16,64,320,[],
        ["{python}","-B",DRIVER,"run","gate"],common)
    add("full",16,64,370,[records[-1]["id"]],["{python}","-B",DRIVER,"run","full"],common)
    add("native",0,16,64,[records[-1]["id"]],["{python}","-B","src/eval_run.py","--split","TUNE","--panel",
        "evidence/native/tune-panels/dev.json","--predictions",FOLDER+"/full/policies.json","--out",
        "evidence/native/dec04-deadline-full-development","--versions","v2.2","--workers","7","--shards","2"],
        ["src/eval_run.py","src/native/score_many.py","src/native/score.py"])
    add("open",0,3,12,[records[-1]["id"]],["{python}","-B",DRIVER,"open"],[DRIVER,"src/native/paired_native.py"])
    return records


def main(submit):
    records=definition()
    frozen={"node":NODE,"rows":1577,"branches":292,"three_arm_calls":4731,"dsw_check":sha(EVAL/"DSW-CHECK.json"),
            "scheduling_note":sha(ROOT/"notes/independent-experiment-queue-dec04.md"),
            "plan":sha(REG),"source_sha256":{p:sha(ROOT/p) for p in set(p for r in records for p in r["files"])},
            "tasks":records}
    plan=EVAL/"QUEUE-PLAN-v2.json"
    if plan.exists() and read(plan)!=frozen:raise ValueError("Deadline queue differs from pre-cutoff registration")
    if not plan.exists():atomic_json(plan,frozen)
    if not submit:print("prepared",len(records),NODE);return
    trigger=read(EVIDENCE/"quota-at-boundary.json")
    if trigger["threshold_percent"]!=45 or trigger["remaining_percent"]>45:raise ValueError("Await the requested closure boundary")
    verified={}
    for r in records:
        spec=POOL/"pools/main/tasks"/(r["id"]+".json")
        if not spec.exists():
            command=[sys.executable,"-B","src/dec04_node.py","--id",r["id"],"--gpus",str(r["cards"]),
                     "--cpus",str(r["cpu"]),"--mem",str(r["mem"]),"--priority",str(r["priority"])]
            for k in r["after"]:command+=["--after",k]
            for k in r["files"]:command+=["--code",k]
            subprocess.run(command+["--",*r["argv"]],cwd=ROOT,check=True)
        registered=read(spec)
        if (registered["required_paths"]!=[str(MARKER)] or registered["group"]!="c3-1204" or
                registered["after"]!=r["after"] or registered["resources"]["gpus"]!=r["cards"] or
                registered["priority"]!=r["priority"]):
            raise ValueError("Queue receipt differs from the registered plan")
        verified[r["id"]]=sha(spec)
    atomic_json(EVAL/"QUEUE-VERIFIED.json",{"status":"BOUND_AND_QUEUED","node":NODE,"boundary":trigger,
                                             "registered_plan":sha(plan),"specs":verified})
    print("verified",len(verified),NODE)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--submit",action="store_true");main(p.parse_args().submit)
