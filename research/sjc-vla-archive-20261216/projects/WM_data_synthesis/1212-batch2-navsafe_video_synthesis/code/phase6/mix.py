"""Keep all first-run rows in relative order, then add only verified repair rows."""
from collections import Counter
import argparse
import math
from pathlib import Path
from random import Random

from common import EPOCHS, REC, TASK, WORK, digest, phase5, read, write

INDEX=WORK/"index"


def bind(source,name):
    INDEX.mkdir(exist_ok=True,parents=True)
    path=INDEX/name
    if not path.exists():
        path.symlink_to(source)
    assert path.resolve(strict=True)==source.resolve(strict=True)


def add(entries,extras,seed):
    shuffled=list(extras)
    rng=Random(seed)
    rng.shuffle(shuffled)
    length=len(entries)+len(extras)
    positions=set(rng.sample(range(length),len(extras)))
    original=iter(entries)
    new=iter(shuffled)
    return [next(new if i in positions else original) for i in range(length)]


def build(qualified):
    release=read(qualified)
    assert release["status"]=="PASS" and release["rows"]
    assert not (REC/"data.json").is_file()
    old=read(phase5.REC/"data.json")
    files=[phase5.WORK/"index"/f"epoch-{i}.json" for i in range(1,EPOCHS+1)]
    assert all(digest(f)==old["epochs"][f.name] for f in files)
    epochs=[read(path) for path in files]
    tokens={r["row"][0] for epoch in epochs for r in epoch}
    extras=[]
    seen=set()
    batches={}
    for item in release["rows"]:
        batch=item["batch"]
        if batch not in batches:
            ix=WORK.parent/batch/"assembled/pack/train/index"
            retained=read(WORK.parent/batch/"qualified.json")
            assert retained["status"]=="PASS"
            proof=read(WORK.parent/batch/"assembled.json")
            assert digest(ix/"manifest.json")==proof["manifest_sha256"]
            approved=set(retained["ids"])
            batches[batch] = ix,{row["sample_id"]:row for row in read(ix/"manifest.json") if row["sample_id"] in approved}
        ix, approved = batches[batch]
        manifest=approved[item["sample_id"]]
        row=manifest["row"]
        assert row[0] not in tokens and row[0] not in seen and any(v["model_generated"] for v in manifest["views"].values())
        seen.add(row[0])
        for suffix in ("inputs","targets"):
            name=f"{row[1]}.{suffix}.pkl"
            bind(ix/name,name)
        extras.append(dict(row=row,source="wm",category=manifest["category"],sample_id=manifest["sample_id"],
                           provenance="phase6_repair",batch=batch))
    for scene in {entry["row"][1] for epoch in epochs for entry in epoch}:
        for suffix in ("inputs","targets"):
            name=f"{scene}.{suffix}.pkl"
            bind(phase5.WORK/"index"/name,name)
    count=old["total_per_epoch"]+len(extras)
    proof={}
    for i,epoch in enumerate(epochs,1):
        mixed=add(epoch,extras,42+i)
        assert [x for x in mixed if "provenance" not in x]==epoch
        assert len({row["row"][0] for row in mixed})==count
        path=INDEX/f"epoch-{i}.json"
        write(path,mixed)
        proof[path.name]=digest(path)
    # Use the same one-step tail, replacing only the synthetic slot with a repaired sample.
    smoke=read(phase5.WORK/"index/smoke.json")
    assert smoke[0]["source"]=="wm" and len(smoke)==22
    smoke[0]=extras[0]
    path=INDEX/"smoke.json"
    write(path,smoke)
    proof[path.name]=digest(path)
    write(REC/"data.json", dict(status="PASS",epochs=proof,base=old["base"],qualified_sha256=digest(qualified),
          old_manifest=old["epochs"],total_per_epoch=count,steps_per_epoch=math.ceil(count/64),
          tail=count%64 or 64,new=len(extras),new_by_category=Counter(r["category"] for r in extras)))
    print(read(REC/"data.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("qualified",type=Path)
    build(p.parse_args().qualified)

