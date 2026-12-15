"""Bundle only runtime modules and accompanying metadata. No shared user environments."""
import shutil,json,hashlib,concurrent.futures as cf
from pathlib import Path
from catalog import ROOT,write
A=ROOT.parents[1]/'Alpamayo/1121-first-baselines/work'
target=ROOT/'stage/runtime'
sources=[(A/'navsim/deps','common',None),(A/'hugsim/runtime/deps','geometry',set('antlr4 antlr4_python3_runtime cv2 geopandas matplotlib matplotlib.libs mpl_toolkits omegaconf opencv_python_headless opencv_python_headless.libs pyogrio pyogrio.libs pyproj pyproj.libs pyquaternion shapely shapely.libs contourpy cycler fontTools fonttools kiwisolver pylab.py pyparsing'.split())),(A/'hugsim/runtime/native','native',{'gsplat'})]
queue=[]
for src,group,keep in sources:
    for d in sorted(src.iterdir()):
        if d.name in ('__pycache__','bin','tests','etc','share','py') or d.is_symlink():continue
        if keep and d.name.split('-')[0] not in keep:continue
        for f in d.rglob('*') if d.is_dir() else [d]:
            rel=f.relative_to(src)
            if any(x in rel.parts for x in ['.git','__pycache__','tests']) or f.suffix in ('.pyc','.pyo') or f.name in ('direct_url.json','RECORD') or f.is_symlink() or not f.is_file():continue
            queue.append((f,target/group/rel))
def copy(pair):
    f,g=pair;g.parent.mkdir(exist_ok=True,parents=True)
    with f.open('rb') as fh:a=hashlib.file_digest(fh,'sha256').hexdigest()
    if not g.exists() or g.stat().st_size!=f.stat().st_size:shutil.copyfile(f,g)
    with g.open('rb') as fh:b=hashlib.file_digest(fh,'sha256').hexdigest()
    assert a==b
    return str(g.relative_to(target)),a
print('files',len(queue),flush=True)
with cf.ThreadPoolExecutor(8) as pool:
    hashes=dict(pool.map(copy,queue))
write(ROOT/'receipts/runtime-sha256.json',hashes);print('complete',len(hashes))
