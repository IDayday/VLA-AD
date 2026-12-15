"""Public-only interface for bounded-dynamics certification."""

from hashlib import sha256
import json
from pathlib import Path
import numpy as np

TASK=Path(__file__).resolve().parents[1]
OUT=TASK/"results/motion-dynamic-cert"
PROTOCOL=TASK/"notes/motion-dynamic-cert.md"
OLD=TASK/"results/motion-label-transport/blind54"
KINDS=("shared","independent","zero")
TEACHERS=("A_constant","B_shared_a","C_independent_a","D_separate")
TIMES=np.arange(17,dtype=float)/4


def read(p):return json.loads(p.read_text())
def write(p,v):
    temp=p.with_suffix(".tmp");temp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+"\n");temp.replace(p)
def digest(p):return sha256(p.read_bytes()).hexdigest()
def arrays(p,**kw):
    temp=p.with_suffix(".part")
    with temp.open("wb") as f:np.savez_compressed(f,**kw)
    temp.replace(p)
def load(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}


def public():
    from motion_label_transport import ACTIONS
    original=OLD/"blind-features.npz"
    if digest(original)!=read(OLD/"blind-lock.json")["features_sha256"]:raise ValueError("Old public archive changed")
    with np.load(original,allow_pickle=False) as f:
        data={k:f[k] for k in ("id","group","fold","paths","speeds")}
    arrays(OUT/"public-paths.npz",**data,actions=np.asarray(ACTIONS))
    write(OUT/"public-lock.json",{"origin":str(original),"origin_sha256":digest(original),
          "allowed_fields":[*data,"actions"],"new_public_sha256":digest(OUT/"public-paths.npz"),
          "new_protocol_sha256":digest(PROTOCOL)})


if __name__=="__main__":public()
