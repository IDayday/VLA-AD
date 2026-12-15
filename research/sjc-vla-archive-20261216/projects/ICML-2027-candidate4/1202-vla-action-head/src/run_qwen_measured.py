"""Compare extraction concurrency on one physical 16-device allocation, then use the measured configuration."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

root=Path("runtime/qwen_backbone_perf")
def command(file,*args):
    subprocess.run([sys.executable,"-u","-B","src/"+file,*map(str,args)],check=True)

p=argparse.ArgumentParser();p.add_argument("mode",choices=("gate","extract"));a=p.parse_args()
if a.mode=="gate":
    command("qwen_backbone_throughput.py","run","--root",root,"--arm","p1")
    command("qwen_backbone_throughput.py","run","--root",root,"--arm","p2")
    command("qwen_backbone_throughput.py","compare","--root",root)
else:
    # The independent comparison publishes one successful binding to a measured true-device choice.
    found=[]
    for file in [*root.glob("*.json"),*root.glob("*/comparison.json")]:
        r=json.loads(file.read_text())
        if isinstance(r,dict) and isinstance(r.get("best"),dict) and "processes_per_device" in r["best"]:found.append((file,r))
    if len(found)!=1 or found[0][1]["best"]["processes_per_device"] not in (1,2):raise ValueError("Missing unambiguous Qwen PPU measurement")
    number=found[0][1]["best"]["processes_per_device"]
    print(found[0][0],number,flush=True)
    command("qwen_backbone_pack.py","launch","--root","runtime/qwen_backbone_full","--split","TRAIN","TUNE","TEST","NAVHARD","--gpus",16,"--processes",number)
