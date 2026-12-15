"""Private half-strength control; immutable main assets and shared queue."""
from pathlib import Path
import os,sys,json,hashlib,datetime,uuid,time
ROOT=Path(__file__).resolve().parents[1]
B16=ROOT.parent;W=B16.parent;S=B16/'stage2_paper_supplement_v1'
def read(path):
    return json.loads(Path(path).read_text())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()
def ref(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))
def save(path,value):
    path=Path(path);assert path.resolve().is_relative_to(ROOT.resolve());path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp');temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');os.link(temporary,path);temporary.unlink()
