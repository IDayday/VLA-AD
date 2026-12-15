"""Remove this run's redundant payloads only after full destination readback."""
from inventory import ROOT,src,receipts,expected,dst,write_json,digest
from stage import now
import json,stat
a=json.loads((receipts/'ACCEPTANCE.json').read_text())
s=json.loads((receipts/'staged.json').read_text())
assert a['status']=='PASS' and a['files']==s['files'] and a['bytes']==s['bytes']
assert a['path']==str(dst) and dst.stat().st_ino==s['inode'] and a['README_sha256']==digest(dst/'README.md')
retained={'DriveSTA/docs/release/SHA256SUMS','DriveSTA/docs/release/archives.json'}
assert src.resolve()==ROOT/'original' and (ROOT/'tmp').resolve()==ROOT/'tmp'
targets={src/r['path']:r['bytes'] for r in expected if r['path'] not in retained}
for name in ('gbytes','gprobe','hfprobe','probe-mirror','test-drive','test.json','verify-mirror','verify-origin','resume.txt','inner.py'):
    p=ROOT/'tmp'/name
    if p.is_file():targets[p]=p.stat().st_size
for p,n in targets.items():
    if not p.exists():continue
    if p.resolve()!=p or not p.is_relative_to(ROOT) or not stat.S_ISREG(p.lstat().st_mode) or p.stat().st_size!=n:raise RuntimeError(str(p))
removed={}
for p,n in targets.items():
    if p.is_file():
        p.unlink()
        removed[str(p.relative_to(ROOT))]=n
for p in sorted({parent for file in targets for parent in file.parents if parent.is_relative_to(src) and parent!=src},key=lambda x:-len(x.parts)):
    if p.is_dir() and not any(p.iterdir()):p.rmdir()
write_json(receipts/'cleanup.json',dict(at=now(),deleted=sum(removed.values()),files=removed))
print('removed duplicate task files and scratch bytes',sum(removed.values()))
