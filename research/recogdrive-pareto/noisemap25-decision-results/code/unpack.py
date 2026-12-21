import os,hashlib,numpy as np
from pathlib import Path
out=Path(os.environ['FEATURE_LOCAL'])
out.mkdir(exist_ok=True, mode=0o700)
src=Path(os.environ['OUT'])/'transfer'
tokens=np.load(Path(os.environ['NAV8'])/'tokens.npy')
rows=np.load(Path(os.environ['OLD'])/'recovery/rebuilt/labels.npz')['row']
h=hashlib.sha256()
with (out/'vision.dat').open('xb') as f:
 f.truncate(len(tokens)*8601600)
 for i in rows:
  v=(src/f'{i}.bin').read_bytes()
  assert len(v)==8601600
  f.seek(int(i)*8601600);f.write(v)
  h.update(hashlib.sha256(v).digest())
assert h.hexdigest()==(src/'digest').read_text()
(out/'small.dat').write_bytes((src/'small.dat').read_bytes())
(out/'complete').write_text(hashlib.sha256(tokens.tobytes()).hexdigest())
