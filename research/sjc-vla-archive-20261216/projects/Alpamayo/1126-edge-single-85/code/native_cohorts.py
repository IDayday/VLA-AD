"""Prepare a log-disjoint confirmation cohort and the complete standard test population without reading any scores."""
from collections import defaultdict
import hashlib
from pathlib import Path
from checkpoint import TASK,read,save,digest,now,checked
REC=TASK/'records/native-contract'
NAMES=('v018-stock-wide','v019-stock-native','v020-stock-clock','v021-stock-motion')
SEEDS=[20261121,20261122,20261123]
KEYS=('token','frame_index','log_name','raw_path','sensor_root','metric_cache')
def order(t):return hashlib.sha256(('native-edge-inputs-20261126/'+t).encode()).digest()
def seal(path,value):
    if path.exists():
        if read(path)!=value:raise ValueError(f'Sealed content mismatch: {path}')
    else:
        save(path,value);path.chmod(0o444)
def main():
    base=TASK.parent/'1121-first-baselines/work/navsim/formal'
    pilot={x['log_name'] for x in read(TASK/'manifests/dev96.json')}
    for stage,split,nparts in [('native384','TUNE',4),('nativefull','TEST',24)]:
        logs=defaultdict(list)
        for f in sorted(base.glob('*-edge-single-'+split.lower()+'-*/plan.json')):
            for c in read(f)['cases']:
                if stage=='native384' and c['log_name'] in pilot:continue
                logs[c['log_name']].append({k:c[k] for k in KEYS})
        if stage=='native384':
            candidates=sorted((c['token'] for cases in logs.values() for c in cases),key=order)
            ends=set(candidates[:384])
        else:ends={c['token'] for cases in logs.values() for c in cases}
        assert len(ends)==(384 if stage=='native384' else 12146)
        groups={}
        for log,items in logs.items():
            items.sort(key=lambda c:c['frame_index'])
            ix={i for i,c in enumerate(items) if c['token'] in ends};want=ix|{i-1 for i in ix if i>0}
            if want:groups[log]=[dict(items[i],endpoint=i in ix) for i in sorted(want)]
        partitions=[[] for _ in range(nparts)]
        for log,rows in sorted(groups.items(),key=lambda x:(-len(x[1]),x[0])):min(partitions,key=len).extend(rows)
        folder=REC/'cohorts'/stage;folder.mkdir(parents=True,exist_ok=True);hashes={}
        for i,items in enumerate(partitions):
            a=folder/f'part-{i:02}.json';seal(a,items);hashes[a.name]=digest(a)
            loc=[{k:c[k] for k in ('token','raw_path','sensor_root','frame_index')} for c in items]
            seal(folder/f'loc-{i:02}.json',loc)
        seal(folder/'MANIFEST.json',dict(stage=stage,split=split,endpoints=len(ends),observations=sum(map(len,partitions)),logs=len(groups),sessions=len({x.rsplit('_',2)[0] for x in groups}),parts=hashes))
    rule=REC/'SELECTION.json'
    if not rule.exists():
        save(rule,dict(utc=now(),versions={n:digest(checked(n)/'CHECKPOINT.json') for n in NAMES},reference=NAMES[0],
            confirm=digest(REC/'cohorts/native384/MANIFEST.json'),test=digest(REC/'cohorts/nativefull/MANIFEST.json'),
            rule='Evaluate all four specified input-only arms on 384 endpoints from TUNE logs outside the 96-log pilot, all three fixed seeds. Advance a candidate only with positive paired means in both metrics over the stock wide reference. Rank by smaller paired gain, then mean paired gain. Always evaluate the precommitted reference on complete NAVTEST. Full-test scores do not enter selection.',
            seeds=SEEDS,success='12,146 complete scenes and both three-seed mean scores >85; declare native model no-output explicitly.'))
        rule.chmod(0o444)
if __name__=='__main__':main()
