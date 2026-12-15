import subprocess
import sys
from pathlib import Path
t=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(t/"src/edge_evening"))
from dispatch import submit,A,B
e="src/edge_expert_distill/";r="runtime/edge-expert-distill/";train=e+"train_expert.py";ev=e+"eval_expert.py"
data=[e+x for x in ("label.py","native.sh","train_expert.py","eval_expert.py","deploy.py")]+["src/edge_evening/feasible.py","src/edge_evening/official.py","src/edge_evening/compact_eval.py"]
if __name__=="__main__":
    name="c4-e4-native-g2-original-fit-source"
    if not (t/"records/edge-cluster/tasks"/(name+".json")).exists():
        args=[sys.executable,"-B","src/edge_cluster/submit.py",name,"--job",A,"--gpus","16","--cpus","80","--mem","360","--priority","-20",
              "--require-input",r+"roster-verified.json","--require-input",r+"smoke/complete.json"]
        for f in (e+"label.py",e+"native.sh","src/edge_backbone/sft.py","src/edge_backbone/sft_contract.py"):args+=["--code",f]
        subprocess.run([*args,"--","bash",e+"native.sh","launch"],cwd=t,check=True,stdout=subprocess.DEVNULL)
    submit("expert-fit-source-features",B,0,11,55,-32,[r+"roster-verified.json"],data,[train,"features"])
    for v,node in (("v1",A),("v2",B)):
        submit("expert-source-"+v,node,0,36,130,-33,[r+"capture/complete.json"],data,[train,"native","--protocol",v])
    submit("expert-source-targets",B,0,9,40,-32,[r+"capture/"+v+"-verified.json" for v in ("v1","v2")]+[r+"features/complete.json"],data,[train,"targets"])
    submit("expert-source-16train",A,16,80,230,-18,[r+"capture/targets-verified.json",r+"smoke-trained/g2-projected-271171/complete.json"],data,[train,"grid"])
    for s,node in (("design",A),("confirm",B),("TEST",A),("NAVHARD",B)):
        internal=s in ("design","confirm");dest=r+("evaluations" if internal else "official")+"/"+s+"/";tag=s.lower()
        submit("expert-"+tag+"-predict",node,0,12,62,-30,[r+"trained/complete.json"]+([] if s=="design" else [r+"frozen-policy.json"]),data,[ev,"predict",s])
        vv=("navhard",) if s=="NAVHARD" else ("v1","v2")
        for v in vv:
            submit("expert-"+tag+"-"+v,B if v=="v2" else A,0,36,160,-31 if s=="design" else -26,[dest+"exports.json"],data,[ev,"panel" if internal else "score",s,"--protocol",v])
        if s=="design" or not internal:submit("expert-"+tag+"-accept",node,0,6,25,-33,[dest+v+"-verified.json" for v in vv],data,[ev,"choose" if internal else "stats",s])
