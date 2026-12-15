"""Check an authorized DLC identity and restrict public-pool admission to its container."""
import argparse
import json
import os
from pathlib import Path
import re
import socket
import sys

from study_common import TASK,load,save

JOBS={"dlcapsaa397jh5ti","dlcg9k5xnudm0dsu"}
# This node-local tmpfs marker expires with its container. Tasks/results remain
# on CPFS. Pool --require-path is checked against the worker's own filesystem.
MARKER=Path("/dev/shm/icml2027-sparse-feedback-1201-admitted")


def identity():
    host=socket.gethostname()
    by_host=re.match(r"^(dlc[a-z0-9]+)-",host)
    ids={v for v in (os.environ.get("PAI_JOB_ID"),os.environ.get("DLC_JOB_ID"),by_host[1] if by_host else None) if v}
    if len(ids)!=1 or not ids.issubset(JOBS):raise RuntimeError(f"Worker is outside the two authorized nodes: {host}")
    return ids.pop(),host


def admit(expected):
    jid,host=identity()
    if jid!=expected:raise RuntimeError("Cloud job and container identity differ")
    if not (TASK/"PLAN.md").is_file():raise RuntimeError("The shared research directory is missing")
    tmpfs=next((r for r in Path("/proc/self/mounts").read_text().splitlines() if r.split()[1]=="/dev/shm"),"")
    if not tmpfs or tmpfs.split()[2]!="tmpfs":raise RuntimeError("The admission marker must be transient container-local memory")
    ident={"job":jid,"hostname":host,"task":str(TASK)}
    save(MARKER,ident,immutable=True)
    save(TASK/"monitor"/f"admitted-{jid}.json",ident)
    print(json.dumps(ident),flush=True)


def require():
    jid,host=identity()
    if load(MARKER)!={"job":jid,"hostname":host,"task":str(TASK)}:
        raise RuntimeError("This worker was not admitted for the study")
    return jid,host


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("admit","check","run"))
    p.add_argument("arguments",nargs=argparse.REMAINDER)
    a=p.parse_args()
    if a.stage=="admit":admit(a.arguments[0])
    elif a.stage=="check":print(require(),flush=True)
    else:
        require()
        os.execvp(a.arguments[0],a.arguments)
