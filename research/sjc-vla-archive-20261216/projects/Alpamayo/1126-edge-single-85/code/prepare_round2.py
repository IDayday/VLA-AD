"""Register two new TUNE populations in disjoint collection sessions, without access to any score."""
import hashlib
from collections import defaultdict
from checkpoint import TASK,read,save,digest

BASE=TASK.parent/'1121-first-baselines/work/navsim/formal'
DEST=TASK/'records/round2-cohorts'
def key(s):return hashlib.sha256(('edge85-dev-round2/'+s).encode()).digest()

def main():
    logs=defaultdict(list)
    for f in sorted(BASE.glob('*-edge-single-tune-*/plan.json')):
        data=read(f);nr=data['ranks']
        for i,c in enumerate(data['cases']):
            ref=f.parent/f'rank-{i%nr:02}'/'predictions'/f'{i//nr:06}.json'
            logs[c['log_name']].append(dict(c,prediction=str(ref)))
    sessions=sorted({log.rsplit('_',2)[0] for log in logs},key=key)
    exclude={c['token'] for c in read(TASK/'manifests/dev96.json')}
    for f in [TASK.parent/'1126-navsim-adaptation/work/dev.json']:
        exclude.update(c['token'] for c in read(f))
    assert len(sessions)==32 and sum(map(len,logs.values()))==17475
    for stage,ss,n in [('dev2048',sessions[:16],2048),('confirm3072',sessions[16:],3072)]:
        selected={log:sorted(items,key=lambda r:r['frame_index']) for log,items in logs.items() if log.rsplit('_',2)[0] in ss}
        endpoint=set(sorted([r['token'] for items in selected.values() for r in items if r['token'] not in exclude],key=key)[:n])
        assert len(endpoint)==n
        dest=DEST/stage;dest.mkdir(parents=True,exist_ok=True)
        partitions=[[] for _ in range(6)]
        groups={}
        for log,items in selected.items():
            chosen={i for i,r in enumerate(items) if r['token'] in endpoint}
            want=chosen|{i-1 for i in chosen if i>0}
            if want:groups[log]=[dict(items[i],endpoint=i in chosen) for i in sorted(want)]
        for log,items in sorted(groups.items(),key=lambda p:(-len(p[1]),p[0])):
            min(partitions,key=len).extend(items)
        catalog={}
        for i,batch in enumerate(partitions):
            p=dest/f'part-{i:02}.json'
            if p.exists():assert read(p)==batch
            else:save(p,batch);p.chmod(0o444)
            catalog[p.name]=digest(p)
        receipt=dict(stage=stage,split='TUNE',endpoints=n,observations=sum(map(len,partitions)),logs=len(groups),
                     sessions=len(ss),collection_ids=ss,parts=catalog)
        f=dest/'MANIFEST.json'
        if not f.exists():save(f,receipt);f.chmod(0o444)
        else:assert read(f)==receipt
        print(stage,n,receipt['observations'],len(ss))
if __name__=='__main__':main()
