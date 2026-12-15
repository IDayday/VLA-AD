"""Publish only the source-ground checks that passed into a renderable repair wave."""
import argparse
from collections import Counter
from pathlib import Path

from prepare import WORK, digest, lines, read, stable, write


def publish(draft,screen,selected,name,traffic=None):
    root=WORK/name
    assert not (root/"ready.json").exists()
    ids={r["sample_id"] for r in selected}
    labels=[r for r in read(draft/"labels.json") if r["sample_id"] in ids]
    assert {r["sample_id"] for r in labels}==ids
    write(root/"episodes.jsonl",selected,jsonl=True)
    write(root/"labels.json",labels)
    receipt=dict(status="PASS", episodes=selected, counts=Counter(r["category"] for r in selected),
                 cameras=sum(len(r["cameras"]) for r in selected), screened=len(read(screen)["rows"]),
                 ground_check=str(screen),ground_sha256=digest(screen),
                 manifest_sha256=digest(root/"episodes.jsonl"))
    if traffic:
        receipt.update(traffic_overlap_check=str(traffic),traffic_overlap_sha256=digest(traffic))
    write(root/"ready.json",receipt)
    print({k:v for k,v in receipt.items() if k!="episodes"})


def freeze(draft,name,categories,shards,traffic=None):
    screen=draft/"ground-screen.json"
    proof=read(screen)
    assert proof["status"]=="PASS" and proof["source_sha256"]==digest(draft/"episodes.jsonl")
    examined={r["sample_id"]:r["decision"] for r in proof["rows"]}
    rows=lines(draft/"episodes.jsonl")
    assert {r["sample_id"] for r in rows}==examined.keys()
    flagged=set()
    if traffic:
        overlap=read(traffic)
        assert overlap["status"]=="PASS" and overlap["manifest_sha256"]==proof["source_sha256"]
        assert overlap["labels_sha256"]==digest(draft/"labels.json")
        assert {r["sample_id"] for r in overlap["rows"]}<=examined.keys()
        flagged={r["sample_id"] for r in overlap["rows"] if r["decision"]=="CHECK"}
    selected=[r for r in rows if examined[r["sample_id"]]=="PASS" and
              r["sample_id"] not in flagged and
              (not categories or r["category"] in categories)]
    used=[r for p in WORK.glob("*/ready.json") for r in read(p)["episodes"]]
    assert selected and not {r["sample_id"] for r in selected}.intersection(r["sample_id"] for r in used)
    assert len(selected)+len(used)<=500
    buckets=[[] for _ in range(shards)]
    load=[0]*shards
    for item in sorted(selected,key=lambda r:(-len(r["cameras"]),stable(r["sample_id"]))):
        i=min(range(shards),key=load.__getitem__)
        buckets[i].append(item)
        load[i]+=len(item["cameras"])
    assert min(load)>=16
    for i,bucket in enumerate(buckets,1):
        publish(draft,screen,bucket,name if shards==1 else f"{name}-{i:02d}",traffic)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("draft",type=Path)
    p.add_argument("name")
    p.add_argument("--categories",nargs="+")
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--traffic-screen",type=Path)
    a=p.parse_args()
    freeze(a.draft.resolve(),a.name,a.categories,a.shards,
           a.traffic_screen.resolve() if a.traffic_screen else None)

