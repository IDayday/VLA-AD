from concurrent.futures import ThreadPoolExecutor
import numpy as np, hashlib, os, json
from pathlib import Path
base=Path(os.environ['FEATURE_LOCAL'])
out=Path(os.environ['OUT'])
tok=np.load(Path(os.environ['NAV8'])/'tokens.npy')
assert len(tok)==103288 and (base/'complete').read_text().strip()==hashlib.sha256(tok.tobytes()).hexdigest()
assert np.memmap(base/'done.dat',mode='r',dtype='uint8').sum()==len(tok)
rows=[]
for t in ['pilot/manifest','dense/manifest','dev']:
 with np.load(out/(t+'.npz')) as d:
  rows.extend(d['row'])
  assert np.array_equal(tok[d['row']].astype(str),d['token'].astype(str))
size=2800*1536*2
assert (base/'vision.dat').stat().st_size==size*len(tok)
fd=os.open(base/'vision.dat',os.O_RDONLY)
def check(i):
 raw=os.pread(fd,size,int(i)*size)
 assert len(raw)==size and np.any(np.frombuffer(raw,dtype=np.uint64))
 return hashlib.sha256(raw).digest()
sha=hashlib.sha256((base/'small.dat').read_bytes())
with ThreadPoolExecutor(4) as ex:
 for part in ex.map(check,sorted(set(rows))): sha.update(part)
os.close(fd)
print(len(tok),len(set(rows)),sha.hexdigest())
