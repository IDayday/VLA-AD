"""Publish native single-scene supervision for each signed physical alternative."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np

from menu import TASK, NAMES, sha

def score(split,proto,smoke,workers):
    home=TASK/"runtime/edge-evening"/("smoke-menu" if smoke else "menu")/split
    signed=json.loads((home/"complete.json").read_bytes());cmds=home/"commands.npz"
    if sha(cmds)!=signed["commands_sha256"]:raise ValueError("Menu changed after physical export")
    dst=home/("native-"+proto)
    if not (dst/"complete.json").is_file():
        with TemporaryDirectory(dir=home) as tmp:
            stage=Path(tmp)/"native"
            argv=[sys.executable,"-B",str(TASK/"src/score_candidates.py"),"--input",str(cmds),"--output",str(stage),"--split","TRAIN",
                  "--protocol",proto,"--workers",str(workers),"--batch-size",str(len(NAMES)),"--verify-per-scene",str(len(NAMES) if smoke else 1)]
            subprocess.run(argv,cwd=TASK,env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1"),check=True)
            stage.rename(dst)
    result=json.loads((dst/"complete.json").read_bytes());metric="score" if proto=="v1" else "score_no_ec"
    if result["input_sha256"]!=signed["commands_sha256"] or result["verified"]<signed["rows"] or result["scenes"]!=signed["rows"]:raise ValueError("Native roster or verification failed")
    with np.load(cmds) as menu:
        if not np.array_equal(menu["tokens"],np.load(dst/"tokens.npy")) or not np.array_equal(menu["candidate_ids"],np.load(dst/"candidate_ids.npy")):raise ValueError("Native labels reordered")
    data=np.load(dst/"metrics.npy",mmap_mode="r")[:,:,result["metric_names"].index(metric)]
    if data.shape!=(signed["rows"],len(NAMES)) or sha(dst/"metrics.npy")!=result["files_sha256"]["metrics.npy"]:raise ValueError("Corrupt native label matrix")
    d=dict(protocol=proto,scenes=signed["rows"],achieved={k:float(100*x) for k,x in zip(NAMES,data.mean(0))},native_sha256=sha(dst/"complete.json"))
    p=home/(proto+"-verified.json");tmp=p.with_suffix(".pending");tmp.write_text(json.dumps(d,indent=2)+"\n");tmp.replace(p)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("split",choices=["fit","design","confirm"]);p.add_argument("proto",choices=["v1","v2"]);p.add_argument("--smoke",action="store_true");p.add_argument("--workers",type=int,default=28);a=p.parse_args();score(a.split,a.proto,a.smoke,a.workers)
