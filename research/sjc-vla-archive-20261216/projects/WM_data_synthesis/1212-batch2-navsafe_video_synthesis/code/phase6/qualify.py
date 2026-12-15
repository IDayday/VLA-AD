"""Freeze reviewed repairs, keeping raw automated dispositions for later comparison."""
import argparse
from collections import Counter
from pathlib import Path

from prepare import WORK, digest, read, write


def unstable_cyclist(row):
    if row["category"]!="R-2":
        return False
    pose=row["features"]["frontal"]
    conflicting_frames=sum(value>.65 for value in pose)>=2 and any(value<-.65 for value in pose)
    return conflicting_frames and max((item["error"] for item in row["flow"]),default=0)>.16


def qualify(batch, review, ground=None, traffic=None):
    root=WORK/batch
    data=read(root/"audit.json")
    proof=read(root/"assembled.json")
    assert data["status"]==proof["status"]=="PASS"
    notes=read(review) if review else {}
    decisions={r["sample_id"]:r for r in data["rows"]}
    if ground:
        checked=read(ground)
        assert checked["status"]=="PASS" and checked["source_sha256"]==digest(root/"episodes.jsonl")
        unsafe={r["sample_id"] for r in checked["rows"] if r["decision"]=="CHECK"}
    else:
        unsafe=set()
    obscured=set()
    if traffic:
        checked=read(traffic)
        assert checked["status"]=="PASS" and checked["manifest_sha256"]==digest(root/"episodes.jsonl")
        assert checked["labels_sha256"]==digest(root/"labels.json")
        obscured={r["sample_id"] for r in checked["rows"] if r["decision"]=="CHECK"}
    reviewed=root/"arbiter.json"
    if reviewed.is_file():
        second=read(reviewed)
        assert second["status"]=="PASS" and second["audit_sha256"]==digest(root/"audit.json")
        agreement={r["sample_id"] for r in second["rows"] if r["decision"]=="RETAIN"}
    else:
        agreement=set()
    appearance=root/"appearance.json"
    weak_contact=set()
    if appearance.is_file():
        evidence=read(appearance)
        assert evidence["status"]=="PASS" and evidence["audit_sha256"]==digest(root/"audit.json")
        for observation in evidence["rows"]:
            assert digest(observation["board"])==observation["board_sha256"]
            frames=[observation["evidence"][i] for i in observation["visible"]]
            if frames.count("pavement")<min(3,len(frames)) or any(x in ("vegetation","other") for x in frames):
                weak_contact.add(observation["sample_id"])
    assert set(notes)<=decisions.keys()
    for sid,note in notes.items():
        assert note["decision"] in {"RETAIN","CHECK","ISOLATE"} and note["observation"]
        assert sid in decisions
    ids=[]
    unstable={sid for sid,row in decisions.items() if unstable_cyclist(row)}
    for sid,row in decisions.items():
        corrected="RETAIN" if sid in agreement and row["reasons"]==["feature_direction_conflict"] else row["decision"]
        if sid in unsafe or sid in obscured or sid in unstable or sid in weak_contact:
            corrected="CHECK"
        final=notes.get(sid,{}).get("decision",corrected)
        if final=="RETAIN":
            ids.append(sid)
    receipt=dict(status="PASS",ids=ids,count=len(ids),by_category=Counter(decisions[k]["category"] for k in ids),
                automated=data["counts"], direction_confirmed=sorted(agreement), ground_flags=sorted(unsafe),
                traffic_overlap_flags=sorted(obscured), bicycle_motion_flags=sorted(unstable),
                robot_contact_flags=sorted(weak_contact), manual=notes,
                audit_sha256=digest(root/"audit.json"))
    write(root/"qualified.json",receipt)
    print({k:v for k,v in receipt.items() if k not in ("ids","manual")})


def release(target):
    rows=[]
    tokens=set()
    for path in sorted(WORK.glob("*/qualified.json")):
        q=read(path)
        root=path.parent
        assert q["status"]=="PASS" and digest(root/"audit.json")==q["audit_sha256"]
        candidates={r["sample_id"]:r for r in read(root/"ready.json")["episodes"]}
        for sid in q["ids"]:
            row=candidates[sid]
            assert row["token"] not in tokens
            tokens.add(row["token"])
            rows.append(dict(batch=root.name,sample_id=sid,category=row["category"],token=row["token"]))
    assert len(rows)>=target
    out=WORK/"qualified.json"
    write(out,dict(status="PASS",rows=rows,total=len(rows),by_category=Counter(x["category"] for x in rows)))
    print(out,len(rows))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="action",required=True)
    q=sub.add_parser("qualify")
    q.add_argument("batch")
    q.add_argument("--review",type=Path)
    q.add_argument("--ground",type=Path)
    q.add_argument("--traffic",type=Path)
    r=sub.add_parser("release")
    r.add_argument("--target",type=int,default=220)
    a=p.parse_args()
    if a.action=="qualify":
        qualify(a.batch,a.review,a.ground,a.traffic)
    else:
        release(a.target)

