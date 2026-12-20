"""Hash exact private inputs without exposing any frame-level information."""
from pathlib import Path
import hashlib, json,sys,platform
import numpy as np
new,p1,prev,dest=map(Path,sys.argv[1:])
inputs={}
def add(root,name,files):
    for p in sorted(files):
        inputs[name+'/'+str(p.relative_to(root))]=hashlib.sha256(p.read_bytes()).hexdigest()
for path in ['full/train-*.npz','full/held-*.npz','pool/D0/*.npz','full/labels.npz','routes.npz']:
    add(new,'source',new.glob(path))
for ref in ('D0','A','IL'):
    add(new,'source',(new/'direct'/ref).glob('*.npz'))
add(p1,'design',[p1/'design'/k for k in ['group.npy','split.npy']])
add(prev,'prior',prev.glob('models/*.npz'))
add(prev,'prior',prev.glob('fair/switch/*.pt'))
add(prev,'prior',[prev/'fair/locked/routes.npz'])
curves={}
for f in sorted([*prev.glob('models/*.npz'),*prev.glob('fair/switch/*.npz')]):
    with np.load(f,allow_pickle=False) as a:
        curves[f.stem]=dict(epoch=int(a['epoch']),validation=a['curve'].tolist())
assert len(curves)==15
doc=dict(version='639d833e44efdef586b2609309ff2ec4f3058b7b',
         cpu_python=platform.python_version(),cpu_numpy=np.__version__,
         labels=196608,fit=6546,validation=1646,init=[19,37,71],control=[91,137],
         sha256=inputs,prior_curves=curves)
(dest/'inputs.json').write_text(json.dumps(doc,indent=1,allow_nan=False)+'\n')
