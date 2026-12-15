"""Register the concrete formal follow-ups authorized at the recorded quota threshold."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

TASK=Path(__file__).resolve().parents[2]
POOL=TASK.parents[1]/"compute-pool/pools/main"
OUT=TASK/"records/edge-cluster"


def sha(p):
    with p.open("rb")as f:return hashlib.file_digest(f,"sha256").hexdigest()


def write(f,doc):
    temp=f.with_suffix(".pending");temp.write_text(json.dumps(doc,indent=2,ensure_ascii=False)+"\n");temp.replace(f)


def relevant():
    return {p.stem for pattern in ("c4-edge-1204-new-generator-*","c4-edge-1204-repeat-native-*") for p in (POOL/"tasks").glob(pattern)}


if __name__=="__main__":
    quota=json.loads((TASK/"records/quota-45-samples.jsonl").read_text().splitlines()[-1])
    if quota["event"]!="wind_down" or quota["remaining"]>45:raise ValueError("Hold the closing registrations until the recorded 45% trigger")
    out=OUT/"wind-down-submissions-dec4.json";prior=OUT/"wind-down-preexisting-dec4.json"
    if not prior.exists():write(prior,{"known_before":sorted(relevant()),"quota":quota,"utc":datetime.now(timezone.utc).isoformat()})
    before=set(json.loads(prior.read_bytes())["known_before"])
    subprocess.run([sys.executable,"-B","src/edge_full_support/submit_replication.py","scores"],cwd=TASK,check=True)
    subprocess.run([sys.executable,"-B","src/edge_proposals/submit_generator_replication.py","all"],cwd=TASK,check=True)
    all_tasks=relevant();new=all_tasks-before;registered={}
    for k in sorted(all_tasks):
        file=POOL/"tasks"/(k+".json");d=json.loads(file.read_bytes())
        nodes=[path.rsplit("/",1)[-1] for path in d["required_paths"] if path.startswith("/dev/shm/") and path.rsplit("/",1)[-1]!="admitted"]
        if len(nodes)!=1 or nodes[0] not in ("dlch36bkb1sl1c3u","dlc1y655hnd6ohva") or d["group"]!="c4-vla1202-edge":
            raise ValueError("The closing job is not confined to one assigned node")
        registered[k]={"created_in_close":k in new,"node":nodes[0],"resources":d["resources"],"required_receipts":d["required_paths"],
                       "public_spec_sha256":sha(file),"project_receipt":str((OUT/"tasks"/file.name).relative_to(TASK))}
    write(out,{"trigger":quota,"registered_at_utc":datetime.now(timezone.utc).isoformat(),"new_jobs":sorted(new),"all_followups":registered,
               "scientific_scope":["Full-source scorer under three paired optimizer seeds on both native benchmarks",
                                   "Each backbone under four fresh generator seeds, four real action-head fits per seed and held-out winner versus point comparisons"]})
    print("closing registrations",len(new),len(all_tasks),flush=True)
