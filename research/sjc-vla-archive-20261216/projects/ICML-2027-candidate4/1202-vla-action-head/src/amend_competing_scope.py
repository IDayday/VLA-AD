"""Retire only our unclaimed superseded cards and preserve their exact bytes for reinspection."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

root=Path(__file__).resolve().parents[1];pool=Path('/mnt/workspace/compute-pool/pools/main')
out=root/'records/scope-amendment-1400';out.mkdir(parents=True,exist_ok=True)
names=['freeze-primary','counter-grid','counter-scores','gradient-main-audit','gradient-main-measure','gradient-transfer-audit','gradient-transfer-measure',
       'student-attainment-analyze','student-attainment-v1','student-attainment-v2']
ids={'c4-1202-'+n for n in names}
for path in (pool/'tasks').glob('*.json'):
    obj=json.loads(path.read_text())
    if obj['group']!='c4-vla1202' and ids.intersection(obj.get('after',[])):raise ValueError('Another project depends on a superseded card')
receipt=[]
for name in names:
    ident='c4-1202-'+name;f=pool/'tasks'/(ident+'.json')
    if (pool/'claims'/ident).exists() or (pool/'results'/f.name).exists() or (pool/'invalid'/f.name).exists():
        receipt.append(dict(id=ident,state='existing claim/receipt left in place'));continue
    raw=f.read_bytes();local=root/'records/tasks'/f.name
    if json.loads(raw)!=json.loads(local.read_text()) or json.loads(raw)['group']!='c4-vla1202':raise ValueError('Foreign or changed task card')
    target=out/f.name
    if target.exists():raise FileExistsError(target)
    if (pool/'claims'/ident).exists():raise ValueError('Card was just claimed')
    os.rename(f,target)
    if target.read_bytes()!=raw:raise ValueError('Archive byte comparison failed')
    receipt.append(dict(id=ident,state='archived before claim',sha256=hashlib.sha256(raw).hexdigest(),archived=str(target),
                        claim_seen_after_atomic_move=(pool/'claims'/ident).exists()))
d=dict(utc=datetime.now(timezone.utc).isoformat(),reason='New competing pre-registrations of action-space correction and local update estimators; positive selection restricted to static library supervision',records=receipt)
(out/'queue-receipt.json').write_text(json.dumps(d,indent=2)+'\n')
print([(x['id'],x['state']) for x in receipt])
