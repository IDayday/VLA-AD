from pathlib import Path
import numpy as np,sys,os,hashlib
from concurrent.futures import ThreadPoolExecutor
root=Path(os.environ['FEATURE_LOCAL'])
tokens=np.load(Path(os.environ['NAV8'])/'tokens.npy')
assert hashlib.sha256(tokens.tobytes()).hexdigest()==(root/'complete').read_text().strip()
out=Path(os.environ['OUT'])/'transfer'
out.mkdir(exist_ok=True)
rows=np.load(Path(os.environ['OLD'])/'recovery/rebuilt/labels.npz')['row']
assert len(rows)==256
def capture(i):
 with open(root/'vision.dat','rb') as f:
  f.seek(int(i)*8601600);v=f.read(8601600)
 assert len(v)==8601600
 with (out/f'{i}.bin').open('xb') as f:f.write(v)
 return hashlib.sha256(v).digest()
with ThreadPoolExecutor(6) as w:
 h=hashlib.sha256(b''.join(w.map(capture,rows))).hexdigest()
(out/'small.dat').write_bytes((root/'small.dat').read_bytes())
(out/'digest').write_text(h)
print('packed',len(rows))
