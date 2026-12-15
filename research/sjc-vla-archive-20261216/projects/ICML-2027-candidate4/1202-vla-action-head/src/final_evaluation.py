"""Run frozen, paired benchmarks. Selection only reads complete development results."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from score_pack import digest
from freeze_final import DEST,ROOT

def read(p):return json.loads(p.read_text())

def frozen():
    record=read(DEST/"selection.json")
    models=read(DEST/"models.json")
    if (record["status"]!="frozen_on_complete_TUNE" or digest(DEST/"models.json")!=record["models_sha256"]
        or digest(ROOT/"config/final-families.json")!=record["contract_sha256"]):raise ValueError("Final selection binding failed")
    if any(digest(Path(m["checkpoint"]))!=m["sha256"] for m in models):raise ValueError("A frozen model changed")
    return record,models

def predict(args):
    _,models=frozen();wanted=12146 if args.split=="TEST" else 5912
    dest=ROOT/"runtime"/("final-single-"+args.split.lower())
    if not dest.exists():
        subprocess.run([sys.executable,"-u","-B","src/infer_policies.py","--mode","launch","--corpus","runtime/corpus-raw","--split",args.split,
                        "--models",str(DEST/"models.json"),"--out",str(dest),"--devices","16","--batch","256"],check=True)
    for m in models:
        data=read(dest/m["name"]/"complete.json");path=dest/m["name"]/(args.split+"-plans.json")
        if data["state_sha256"]!=m["sha256"] or data["count"]!=wanted or data["predictions_sha256"]!=digest(path):
            raise ValueError(f"Missing or changed predictions for {m['name']}/{args.split}")
    print(f"Validated {wanted} observations for each of {len(models)} frozen policies",flush=True)

def score(args):
    selection,models=frozen();split="NAVHARD" if args.protocol=="navhard" else "TEST";label=split.lower();counts={"TEST":12146,"NAVHARD":5912}
    declarations=[]
    for m in models:
        base=ROOT/"runtime"/("final-single-"+label)/m["name"]
        pred=base/(split+"-plans.json")
        rr=read(base/"complete.json")
        if digest(pred)!=rr["predictions_sha256"] or rr["state_sha256"]!=m["sha256"] or rr["count"]!=counts[split]:raise ValueError("Unfrozen model output")
        declarations.extend(["--predictions",m["name"]+"="+str(pred)])
    native=ROOT/"runtime"/("features_il_frozen_"+label)
    rr=read(native/"complete.json");pred=native/"features_predictions.json"
    if (rr["count"]!=counts[split] or digest(pred)!=rr["predictions_sha256"] or rr["recipe"]["noise"]!=0 or rr["recipe"]["seed"]!=20261008):raise ValueError("Native IL protocol mismatch")
    declarations.extend(["--predictions","public-il="+str(pred)])
    out=ROOT/"results"/"frozen-primary-v1"/args.protocol
    out.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(["bash","src/score_policies.sh","--protocol",args.protocol,"--split",split,*declarations,
                    "--output",str(out),"--workers",str(args.workers),"--verify-scenes","4"],check=True)
    result=read(out/"complete.json")
    if result["scenes"]!=counts[split] or not {selection["primary_name"],selection["control_name"],"public-il"}<=result["models"].keys():raise ValueError("Incomplete formal results")

def hugsim(args):
    selected,models=frozen();name=selected["primary_name" if args.arm=="primary" else "control_name"]
    chosen=next(m for m in models if m["name"]==name)
    where=ROOT/"runtime"/f"transfer_raw1536_final_{args.arm}_{args.controller}_s0"
    driver="src/transferraw_hugsim.sh"
    if not (where/"protocol.json").exists():
        subprocess.run([driver,"prepare","--root",str(where),"--checkpoint",chosen["checkpoint"],"--policy-module","continuous_policy","--feature-width","1536",
                        "--controllers",args.controller,"--noises","0"],check=True)
    subprocess.run([driver,"launch","--root",str(where),"--gpus","16"],check=True)

def alpasim(args):
    selected,models=frozen();chosen=next(m for m in models if m["name"]==selected["primary_name"])
    dest=ROOT/"runtime"/f"alpasim-final875-shard{args.shard:02}"
    subprocess.run(["src/alpasim_run.sh","--output",str(dest),"--checkpoint",chosen["checkpoint"],"--policy-module","continuous_policy","--feature-width","1536",
                    "--profile","sdk22","--seed","20261122","--shards",str(args.shards),"--shard",str(args.shard),"--ranks","16",
                    "--port-base",str(23560+args.shard*256)],check=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(required=True)
    a=sub.add_parser("predict");a.add_argument("--split",required=True,choices=("TEST","NAVHARD"));a.set_defaults(fn=predict)
    a=sub.add_parser("score");a.add_argument("--protocol",required=True,choices=("v1","v2","navhard"));a.add_argument("--workers",type=int,default=32);a.set_defaults(fn=score)
    a=sub.add_parser("hugsim");a.add_argument("--arm",choices=("primary","control"),required=True);a.add_argument("--controller",choices=("strict_upstream","corrected_heading_v1"),required=True);a.set_defaults(fn=hugsim)
    a=sub.add_parser("alpasim");a.add_argument("--shards",type=int,default=4);a.add_argument("--shard",type=int,required=True);a.set_defaults(fn=alpasim)
    args=parser.parse_args();args.fn(args)
