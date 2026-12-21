"""Validate every staged row against its source digest before retiring temporary copies."""
import concurrent.futures,os,hashlib,json
from pathlib import Path
import numpy as np
p=Path(os.environ['OUT'])/'fit-cache'
ids=np.load(p/'rows.npy')
h=np.load(p/'hash.npy')
assert len(set(ids))==len(ids)==len(h)
width=2800*1536*2
fd=os.open(p/'vision.dat',os.O_RDONLY)
def verify(item):
    j,r=item
    buf=os.pread(fd,width,width*int(r))
    assert len(buf)==width and hashlib.sha256(buf).digest()==h[j].tobytes()
    return j
with concurrent.futures.ThreadPoolExecutor(6) as ex:
    assert list(ex.map(verify,enumerate(ids)))==list(range(len(ids)))
os.close(fd)
print(json.dumps(dict(rows=len(ids),all_verified=True,hashes_sha256=hashlib.sha256(h.tobytes()).hexdigest(),
                      small_sha256=hashlib.sha256((p/'small.dat').read_bytes()).hexdigest()),indent=1))
