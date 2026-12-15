from pathlib import Path
import json, hashlib, os
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
REC=ROOT/'records'
WORK=ROOT/'work'
B=ROOT.parents[1]/'LoopVLA/1207-batch2-super-navsim-labeling'
V=ROOT.parent/'1210-edge-navsim-llm-only/stage6/v2'
SIM=Path('/mnt/data/simscale/dataset')
def sha(b):
    return hashlib.sha256(b).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def dump(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp'+str(os.getpid()))
    tmp.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(p)
def stream(p):
    with p.open() as f:
        for line in f: yield json.loads(line)
def seed(token):
    return int(sha(token.encode())[:8],16)
