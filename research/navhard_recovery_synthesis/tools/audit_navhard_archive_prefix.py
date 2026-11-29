"""Sample a bounded compressed prefix; does not replace complete archive verification."""
import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path, PurePosixPath

p=argparse.ArgumentParser()
p.add_argument('--prefix',type=Path,required=True)
p.add_argument('--bytes',type=int,default=4*1024*1024)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
with a.prefix.open('rb') as f: prefix=f.read(a.bytes)
assert len(prefix)==a.bytes
rows=[]
try:
    with tarfile.open(fileobj=io.BytesIO(prefix),mode='r|gz') as tar:
        for e in tar:
            parts=PurePosixPath(e.name).parts
            if not e.isfile() or len(parts)<2 or parts[-2]!='synthetic_scene_pickles': continue
            if parts[-1] in ('.','..') or not parts[-1].endswith('.pkl'): continue
            f=tar.extractfile(e); assert f is not None
            contents=f.read()
            local=Path('/mnt/navsim/navhard_two_stage/synthetic_scene_pickles')/parts[-1]
            official=hashlib.sha256(contents).hexdigest()
            actual=hashlib.sha256(local.read_bytes()).hexdigest() if local.is_file() else None
            rows.append({'file':parts[-1],'upstream_sha256':official,'local_sha256':actual,'equal':official==actual})
except (tarfile.ReadError,EOFError):
    pass
assert rows
out={'status':'partial_sample_only','prefix':str(a.prefix.resolve()),'prefix_bytes':len(prefix),
     'prefix_sha256':hashlib.sha256(prefix).hexdigest(),'compared':len(rows),'equal':sum(x['equal'] for x in rows),
     'records':rows,'caveat':'Complete archive checksum has not been established; only complete entries in this gzip prefix were compared.'}
with a.output.open('x') as f: json.dump(out,f,indent=2);f.write('\n')
print(json.dumps({k:v for k,v in out.items() if k!='records'}))
