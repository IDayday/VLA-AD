import sys,os
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,os.environ['H'])
from live import generate
rank,k=map(int,sys.argv[1:])
root=Path(os.environ['OUT'])
for arm in ('direct','mse','rank'):
    dest=root/'live'/f'{arm}-{k}'
    f=dest/f'part-{rank}.npz'
    if not f.exists():
        generate(SimpleNamespace(rank=rank,world=32,k=k,arm=arm,models=root/'models/top1',out=dest))
    print(k,arm,rank,f.stat().st_size,flush=True)
