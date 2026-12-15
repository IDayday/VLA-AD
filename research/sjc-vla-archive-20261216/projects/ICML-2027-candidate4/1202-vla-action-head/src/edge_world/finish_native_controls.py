"""Complete independent teacher-menu controls after the primary student source scores are bound."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from full_native import ROOT, TASK, merge

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("version",choices=("v1","v2"))
    p.add_argument("--lanes",type=int,choices=(1,2,3),required=True)
    p.add_argument("--workers",type=int,required=True)
    args=p.parse_args()
    source=TASK/"runtime/edge-scale-support/packed/complete.json"
    proof=json.loads(source.read_bytes())
    if proof["rows"]!=72075 or proof["status"]!="FULL_STUDENT_SCORE_SURFACE_VERIFIED":
        raise ValueError("Reserve the first CPU turn for the actual deployed student's full returns")
    if args.lanes*args.workers>len(os.sched_getaffinity(0)):
        raise ValueError("The parallel teacher replays exceed allocated cores")
    required=[(part,shard) for part in (1,2,3) for shard in (0,1,2)]
    remaining=[(p,s) for p,s in required if not (ROOT/f"part-{p}"/f"{args.version}-{s}"/"complete.json").is_file()]
    def run(cell):
        part,shard=cell
        env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        subprocess.run([sys.executable,"-B",str(Path(__file__).with_name("full_native.py")),"score",
                        "--part",str(part),"--shard",str(shard),"--version",args.version,"--workers",str(args.workers)],env=env,check=True)
    with ThreadPoolExecutor(args.lanes) as pool:
        list(pool.map(run,remaining))
    if not (ROOT/(args.version+"-complete.json")).is_file():
        merge(args.version)
    final=json.loads((ROOT/(args.version+"-complete.json")).read_bytes())
    if final["scenes"]!=72075 or final["native_actions"]!=72075*64:
        raise ValueError("Incomplete teacher-control coverage")
    print(json.dumps(final,sort_keys=True),flush=True)
