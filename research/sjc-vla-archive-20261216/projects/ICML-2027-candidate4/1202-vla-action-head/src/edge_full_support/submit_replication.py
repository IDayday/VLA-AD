"""Register marker-gated full-benchmark follow-ups for the frozen optimization repetitions."""
import argparse
from pathlib import Path
import subprocess
import sys

T=Path(__file__).resolve().parents[2]
A="dlch36bkb1sl1c3u";B="dlc1y655hnd6ohva"
R="runtime/edge-scale-replication/"
SCRIPT="src/edge_full_support/replicate_scale.py"
PAIR="src/edge_proposals/replication_statistics.py"


def submit(suffix,node,cores,priority,inputs,args,memory=120):
    name="c4-edge-1204-repeat-native-"+suffix
    spec=T.parents[1]/"compute-pool/pools/main/tasks"/(name+".json")
    if spec.exists():return
    cmd=[sys.executable,"-B",str(T/"src/edge_cluster/submit.py"),name,"--job",node,"--gpus","0","--cpus",str(cores),"--mem",str(memory),"--priority",str(priority)]
    if args[0]=="src/edge_cluster/replication_navhard.py":cmd += ["--code",args[0]]
    for code in (SCRIPT,PAIR,"src/edge_full_support/scale_eval.py","src/edge_full_support/scale_fit.py","src/edge_proposals/navhard_pairing.py",
                 "src/score_policies.py","research/edge-scale-optimization-replication.md"):cmd+=["--code",code]
    for f in inputs:cmd+=["--require-input",f]
    subprocess.run([*cmd,"--","{python}","-B",*args],cwd=T,check=True,stdout=subprocess.DEVNULL);print(name,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("phase",choices=("exports","scores"));kind=p.parse_args().phase
    for split,node,proto in (("TEST",A,("v1","v2")),("NAVHARD",B,("navhard",))):
        prefix=R+split+"/";code=split.lower()
        if kind=="exports":
            submit(code+"-export",node,24,6,[R+"trained/complete.json","runtime/edge-scale-support/evaluation/base/design/freeze.json"],
                   [SCRIPT,"export","--split",split])
        else:
            for v in proto:
                native=[SCRIPT,"score","--split",split,"--protocol",v]
                if v=="navhard":
                    submit(code+"-"+v,node,28,7,[prefix+"exports.json"],["src/edge_cluster/replication_navhard.py",*native],180)
                else:
                    submit(code+"-"+v,node if v!="v2" else B,51,7,[prefix+"exports.json"],[*native,"--workers","46"])
            submit(code+"-stats",node,6,6,[prefix+v+"-verified.json" for v in proto],[PAIR,split])
