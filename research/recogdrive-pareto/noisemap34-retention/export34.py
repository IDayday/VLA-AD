"""Local staging of completed, additive outputs only. No private paths in payload."""
import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
from engine34 import put, root


def read(f):
    with f.open() as h:
        return json.load(h)


def stage(dest,seed):
    d=root()
    # Explicit allowlist. The public writer never receives media or per-row data.
    for kind in ("status","counterfactual","reference","grad","probe"):
        folder=d/"public"/kind
        for p in folder.rglob("*.json*"):
            if not p.name.endswith((".json",".json.gz")):
                continue
            t=dest/p.relative_to(d/"public")
            t.parent.mkdir(parents=True,exist_ok=True)
            tmp=t.with_name(t.name+".writing")
            shutil.copyfile(p,tmp)
            tmp.replace(t)
    stage=d/f"private/seed{seed}"
    rec={}
    if seed==901931:
        rec["G0"]=dict(alias="R32 E",seed=seed,extra_training_feedback=0)
    for arm in (("G1","G2") if seed==901931 else ("G0","G1","G2")):
        h=stage/"training"/arm
        if not (h/"config.json").exists():
            continue
        conf=read(h/"config.json")
        info=dict(config=conf)
        rec[arm]=info
        if (h/"progress.json").exists():
            info["progress"]=read(h/"progress.json")
            last=info["progress"]["step"]
            per=conf["per_epoch"]
            for start in range(0,last,per):
                e=f"epoch{start//per+1:02}"
                end=min(start+per,last)
                target=dest/f"seed{seed}/training/{arm}/{e}-{end:06}.jsonl.gz"
                if target.exists():
                    continue
                target.parent.mkdir(parents=True,exist_ok=True)
                tmp=target.with_suffix(".writing")
                with tmp.open("wb") as sink,gzip.GzipFile(fileobj=sink,mode="wb",mtime=0) as z:
                    for step in range(start+1,end+1):
                        z.write((h/"records"/e/f"step{step:06}.json").read_bytes())
                tmp.replace(target)
                # Partial snapshots are replaced by an epoch file in this
                # isolated results folder, never in training storage.
                for older in target.parent.glob(e+"-*.jsonl.gz"):
                    if older!=target:
                        older.unlink()
        for panel in ("dev","extra"):
            for f in (stage/"evaluation"/panel/arm).glob("epoch*/counts.json"):
                put(dest/f"seed{seed}/evaluation/{panel}/{arm}/{f.parent.name}.json.gz",read(f))
    put(dest/f"seed{seed}/execution.json",rec)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=901931)
    p.add_argument("--dest",type=Path,required=True)
    a=p.parse_args()
    stage(a.dest,a.seed)

