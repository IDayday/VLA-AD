"""Materialize the rows used in fitting and inner validation at their original offsets."""
import os,sys,hashlib,concurrent.futures,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(os.environ['P'])/'noisemap23-scorer'))
import bank
base=Path(os.environ['FEATURE_LOCAL'])
dest=Path(os.environ['OUT'])/'fit-cache'
dest.mkdir(exist_ok=True)
tokens=np.load(Path(os.environ['NAV8'])/'tokens.npy')
sig=hashlib.sha256(tokens.tobytes()).hexdigest()
assert (base/'complete').read_text().strip()==sig
fit,_,va=bank.training_rows(os.environ['P1'])
rows=np.sort(np.r_[fit,va])
selected=rows[np.linspace(0,len(rows)-1,8,dtype=int)]
tr=np.concatenate([np.load(p)['row'] for p in sorted((Path(os.environ['R24'])/'fresh').glob('raw-*.npz'),key=lambda p:int(p.stem.split('-')[-1]))])
assert len(tr)==16384 and len(va)==1646
assert hashlib.sha256(tr.tobytes()).hexdigest()=='c9e51859b03993b9a5393056c4d799f8f238bc3fd1c1da908ff3fcbcb0fbe25e'
ids=np.unique(np.r_[tr,va,selected])
src=os.open(base/'vision.dat',os.O_RDONLY)
dst=os.open(dest/'vision.dat',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
size=2800*1536*2
os.ftruncate(dst,len(tokens)*size)
def put(i):
 pos=int(i)*size
 data=os.pread(src,size,pos)
 assert len(data)==size and os.pwrite(dst,data,pos)==size
 return hashlib.sha256(data).digest()
with concurrent.futures.ThreadPoolExecutor(10) as ex:
 hashes=[]
 for i,d in enumerate(ex.map(put,ids)):
  hashes.append(d)
  if i%1000==0:print(i,time.asctime(),flush=True)
os.close(dst)
os.close(src)
np.save(dest/'rows.npy',ids)
np.save(dest/'hash.npy',np.frombuffer(b''.join(hashes),dtype='u1').reshape(-1,32))
(dest/'small.dat').write_bytes((base/'small.dat').read_bytes())
(dest/'complete').write_text(sig)
print('done',len(ids),flush=True)
