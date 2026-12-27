"""Export only fixed numerical records. No analysis or per-scene records."""
import argparse
import gzip
from pathlib import Path
import shutil
from queue32 import read_progress, save


def live_progress(folder):
    saved = read_progress(folder/"progress.json")
    epochs = sorted((folder/"records").glob("epoch*"))
    if epochs:
        records = sorted(epochs[-1].glob("step*.json"))
        if records:
            last = read_progress(records[-1])
            return {k:last[k] for k in ("step","epoch","arm","seed","training_scores","optimizer_steps")}
    return saved


def compressed(source, target):
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp = target.with_suffix(".writing")
    with source.open("rb") as f, tmp.open("wb") as sink, gzip.GzipFile(fileobj=sink,mode="wb",mtime=0) as out:
        shutil.copyfileobj(f,out)
    tmp.replace(target)


def export(root, dest):
    dest.mkdir(parents=True,exist_ok=True)
    state = read_progress(root/"queue.json")
    prior = read_progress(dest/"status.json").get("jobs",{})
    progress = {}
    for arm in state.get("arms",[]):
        folder = root/"training"/arm
        cfg = read_progress(folder/"config.json")
        now = live_progress(folder)
        progress[arm] = {"settings":cfg,"progress":now,"runtime":read_progress(folder/"runtime.json"),
                         "runtime_history":{p.stem:read_progress(p) for p in folder.glob("runtime-*.json")}}
        end = now.get("step",0)
        per = cfg.get("per_epoch",1330)
        for start in range(0,end,per):
            e = f"epoch{start//per+1:02}"
            last = min(end,start+per)
            path = dest/"training"/arm/(e+".jsonl.gz")
            path.parent.mkdir(parents=True,exist_ok=True)
            if last==start+per and prior.get(arm,{}).get("progress",{}).get("step",0)>=last and path.exists():
                continue
            tmp = path.with_suffix(".writing")
            with tmp.open("wb") as sink, gzip.GzipFile(fileobj=sink,mode="wb",mtime=0) as out:
                for t in range(start+1,last+1):
                    with (folder/"records"/e/f"step{t:06}.json").open("rb") as record:
                        shutil.copyfileobj(record,out)
            tmp.replace(path)
    for task,rc in state.get("finished",{}).items():
        if rc:
            continue
        if task == "cache":
            target = dest/"cache.json.gz"
            if not target.exists():
                compressed(root/"cache"/"counts.json",target)
        elif "/" in task:
            panel,arm,num = task.split("/")
            tag = "epoch"+num
            target = dest/"evaluation"/panel/arm/(tag+".json.gz")
            if not target.exists():
                compressed(root/"evaluation"/panel/arm/tag/"counts.json",target)
    save(dest/"status.json",dict(
        seed=state.get("seed"), jobs=progress, finished=state.get("finished",{}),
        running=list(state.get("running",{}))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--dest",type=Path,required=True)
    p.add_argument("--seed",type=int,default=901931)
    a = p.parse_args()
    export(a.out/f"seed{a.seed}",a.dest/f"seed{a.seed}")

