"""Raise urgency of unclaimed candidate4 work with conservative takeover of its immutable definition."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

T=Path(__file__).resolve().parents[2];POOL=T.parents[1]/"compute-pool/pools/main"
def read(p):
    for attempt in range(4):
        try:return json.loads(p.read_bytes())
        except (OSError,ValueError):
            if attempt==3:raise
            time.sleep(.15)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(i,priority,node=None):
    if not i.startswith("c4-e4-"):raise ValueError("Only the current candidate4 experiments may be reissued")
    old=POOL/"tasks"/(i+".json");local=T/"records/edge-cluster/tasks"/old.name
    if not old.is_file() or digest(old)!=digest(local):raise ValueError("The original definition is not signed")
    spec=read(old)
    if spec["group"]!="c4-vla1202-edge" or spec["resources"]["gpus"]!=0:raise ValueError("Only already-authorized CPU work is supported")
    if any((POOL/k/(i if k=="claims" else old.name)).exists() for k in ("claims","results","invalid")):print("prior attempt already accounted",i);return
    nodes=[s.rsplit("/",1)[-1] for s in spec["required_paths"] if s.startswith("/dev/shm") and not s.endswith("/admitted")]
    permitted=("dlc1y655hnd6ohva","dlch36bkb1sl1c3u")
    if len(nodes)!=1 or nodes[0] not in permitted or (node is not None and node not in permitted):raise ValueError("Unexpected node")
    old_node=nodes[0];dest=node or old_node
    new=i+"-p"+str(abs(priority))+("-"+dest if dest!=old_node else "")
    if spec['requires_status'] or not spec['allow_idle_fill'] or spec['exclusive'] or spec['environment']:
        raise ValueError("The original task has extra coupling that must be handled explicitly")
    argv=spec["argv"];cut=argv.index("--");args=[sys.executable,"-B","src/edge_cluster/submit.py",new,"--job",dest,"--gpus","0","--cpus",str(spec["resources"]["cpus"]),"--mem",str(spec["resources"]["memory_gb"]),"--priority",str(priority)]
    for code in spec["code_files"]:
        p=Path(code.replace("{workspace}",str(T.parents[1])))
        if p==T/"src/edge_cluster/node.py":continue
        if digest(p)!=spec["code_files"][code]:raise ValueError("Code has changed")
        args+=["--code",str(p.relative_to(T))]
    for path in spec["required_paths"]:
        if not path.startswith("/dev/shm"):args+=["--require-input",str(Path(path).relative_to(T))]
    for after in spec['after']:args+=['--after',after]
    now=datetime.now(timezone.utc);archive=POOL/"archive"/("c4-current-urgency-"+now.strftime("%Y%m%dT%H%M%S%fZ"));archive.mkdir()
    saved=archive/old.name;old.rename(saved)
    # A worker could have read an earlier ready list. Wait through its next live cycle before publication.
    live=POOL/"nodes"/(nodes[0]+"-master-0")/"LIVE.json"
    deadline=time.monotonic()+80
    while time.monotonic()<deadline:
        if (POOL/"claims"/i).exists():
            saved.rename(old);print("Existing task was claimed",i);return
        if datetime.fromisoformat(read(live)["time"]).timestamp()>now.timestamp()+8:break
        time.sleep(2)
    else:
        saved.rename(old);raise RuntimeError("Fresh worker heartbeat not observed")
    if (POOL/"claims"/i).exists():
        saved.rename(old);return
    try:subprocess.run([*args,"--",*argv[cut+1:]],cwd=T,check=True,stdout=subprocess.DEVNULL)
    except BaseException:
        if not (POOL/"tasks"/(new+".json")).exists():saved.rename(old)
        raise
    target=POOL/"tasks"/(new+".json");new_spec=read(target)
    expected_args=list(argv);expected_args[argv.index('--job')+1]=dest
    expected_paths=[p.replace(old_node,dest) if p.startswith('/dev/shm/') else p for p in spec['required_paths']]
    if (expected_args!=new_spec["argv"] or expected_paths!=new_spec["required_paths"] or
        {k for k in spec if spec[k]!=new_spec[k]}-{'id','submitted','submitted_ns','priority','argv','required_paths'}):
        raise ValueError("New task changed the scientific operation")
    dst=T/"records/edge-cluster"/(new+"-reflow.json");dst.write_text(json.dumps(dict(original=i,archive=str(saved),old_digest=digest(saved),replacement=new,new_digest=digest(target),priority=priority,prior_node=old_node,node=dest,reason="Use free CPU cores alongside current 16-card jobs"),indent=2)+"\n")
    print("Registered",new)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("job");p.add_argument("priority",type=int);p.add_argument("--node");a=p.parse_args();main(a.job,a.priority,a.node)
