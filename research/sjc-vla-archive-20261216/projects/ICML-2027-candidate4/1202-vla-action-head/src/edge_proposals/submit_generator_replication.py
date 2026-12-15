"""Submit the independent matched-generator training and its native evaluation chain."""
from pathlib import Path
import argparse
import subprocess
import sys

TASK=Path(__file__).resolve().parents[2]
ROOT="runtime/edge-generator-seed-replication/"
SCRIPT="src/edge_proposals/generator_replication.py"
NODES={"release":"dlch36bkb1sl1c3u","sft-g2":"dlc1y655hnd6ohva"}


def submit(name,bone,gpus,cpus,memory,priority,receipts,action,extra=()):
    id="c4-edge-1204-new-generator-"+bone+"-"+name
    pool=TASK.parents[1]/"compute-pool/pools/main/tasks"
    if (pool/(id+".json")).exists():return
    argv=[sys.executable,"-B",str(TASK/"src/edge_cluster/submit.py"),id,"--job",NODES[bone],"--gpus",str(gpus),
          "--cpus",str(cpus),"--mem",str(memory),"--priority",str(priority)]
    for c in [SCRIPT,"src/edge_proposals/full_fit.py","src/edge_proposals/full_eval.py","src/edge_proposals/model.py","src/edge_proposals/navhard_pairing.py",
              "src/edge_student/model.py","src/score_policies.py","research/edge-generator-seed-replication.md"]:argv+=["--code",c]
    for p in receipts:argv+=["--require-input",p]
    run=[SCRIPT,action,"--bone",bone,*extra]
    if action=="score" and "navhard" in extra:
        wrapper="src/edge_cluster/replication_navhard.py"
        argv += ["--code",wrapper]
        run=[wrapper,*run]
    subprocess.run([*argv,"--","{python}","-B",*run],cwd=TASK,check=True,stdout=subprocess.DEVNULL)
    print(id,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","benchmarks","all"))
    parser.add_argument("--bone",choices=tuple(NODES))
    args=parser.parse_args()
    for bone in ((args.bone,) if args.bone else tuple(NODES)):
        base=ROOT+bone+"/"
        if args.stage in ("fit","all"):
            submit("fit",bone,16,68,270,4,[ROOT+"engineering/complete.json","runtime/edge-proposal-transfer/full/labels/complete.json"],"grid")
        if args.stage=="fit":continue
        for split,protocols in (("TEST",("v1","v2")),("NAVHARD",("navhard",))):
            who=base+split+"/";label=split.lower()
            submit(label+"-export",bone,0,28,100,8,[base+"trained.json","runtime/edge-full-controls/benchmark-v1/"+split+"/"+bone+"/input-binding.json"],
                   "export",["--split",split])
            for v in protocols:
                flags=["--split",split,"--protocol",v]
                if v=="navhard":
                    submit(label+"-"+v,bone,0,28,180,9,[who+"exports.json"],"score",flags)
                else:
                    submit(label+"-"+v,bone,0,45,100,9,[who+"exports.json"],"score",[*flags,"--workers","40"])
            submit(label+"-summary",bone,0,6,20,8,[who+v+"-verified.json" for v in protocols],"summary",["--split",split])
