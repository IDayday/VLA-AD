"""Apply only the frozen observation-derived SGDrive expansion. Never load scores."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,time,fcntl,json,sqlite3,ast
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
WORK=ROOT/'warp_oracle'
DEST=ROOT.parent/'research_v2/warps'
SCRIPTS=ROOT.parent/'scripts'
DB=ROOT.parents[1]/'qwen_drive_64_wta_20261128/data/navtest_native_export/scenes.sqlite'
sys.path.insert(0,str(SCRIPTS))
from intent_model import expand

@torch.inference_mode()
def main():
    assert __debug__ and os.uname().nodename==os.environ['EVAL_HOST']
    assert os.environ['EVAL_CGROUP_ID'] in Path('/proc/self/cgroup').read_text()
    torch.set_num_threads(1)
    t0=time.monotonic()
    with sqlite3.connect(f'file:{DB}?mode=ro',uri=True) as c:
        rows=c.execute('select token,log_name from scenes order by token').fetchall()
    tokens,logs=map(np.asarray,zip(*rows))
    assert len(rows)==len(set(tokens))==12146 and len(set(logs))==136
    src=(SCRIPTS/'intent_model.py').read_text()
    fn,=[f for f in ast.parse(src).body if isinstance(f,ast.FunctionDef) and f.name=='expand']
    code=ast.get_source_segment(src,fn)
    archive=WORK/'expand_frozen.txt'
    if archive.exists():assert archive.read_text()==code
    else:archive.write_text(code)
    DEST.mkdir(exist_ok=True)
    expected=set()
    for i in range(0,len(rows),8):
        sl=slice(i,i+8);n=len(tokens[sl]);name=f'{i:05}.npz'
        expected.add(name)
        with np.load(ROOT/'pred'/name,allow_pickle=False) as z:
            assert np.array_equal(tokens[sl],z['tokens']) and np.array_equal(logs[sl],z['logs'])
            x=z['rl']
        assert x.dtype==np.float32 and x.shape==(n,8,3) and np.isfinite(x).all()
        w=expand(torch.from_numpy(x.copy()).to(device='cpu',dtype=torch.float32))
        assert w.device.type=='cpu' and not w.requires_grad
        w=w.numpy()
        assert w.shape==(n,25,8,3) and w.dtype==np.float32 and np.isfinite(w).all()
        assert np.array_equal(w[:,12].view(np.uint32),x.view(np.uint32))
        p=DEST/name
        if not p.exists():
            tmp=p.with_suffix(f'.{os.getpid()}.tmp')
            with tmp.open('xb') as f:
                np.savez(f,tokens=tokens[sl],logs=logs[sl],warps=w)
            tmp.replace(p)
        with np.load(p,allow_pickle=False) as z:
            assert set(z.files)=={'tokens','logs','warps'}
            assert np.array_equal(tokens[sl],z['tokens']) and np.array_equal(logs[sl],z['logs'])
            assert np.array_equal(z['warps'].view(np.uint32),w.view(np.uint32))
        if i%2000==0:print('verified',i+n,flush=True)
    assert {p.name for p in DEST.glob('*.npz')}==expected
    out=WORK/'bank.json';tmp=out.with_suffix('.tmp')
    result=dict(utc=datetime.now(timezone.utc).isoformat(),argv=[sys.executable,*sys.argv],
          source=str(ROOT/'pred'),destination=str(DEST),fields=['tokens','logs','warps'],
          logs=136,scenes=len(rows),blocks=len(expected),k=25,exact_center=12,device='cpu',dtype='torch.float32',
          torch_version=torch.__version__,model=str(SCRIPTS/'intent_model.py'),frozen_expansion=str(archive),
          training=False,labels=False,seconds=time.monotonic()-t0,validated=True)
    tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(out)
    print(result)
if __name__=='__main__':
    WORK.mkdir(exist_ok=True)
    with (WORK/'bank.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
