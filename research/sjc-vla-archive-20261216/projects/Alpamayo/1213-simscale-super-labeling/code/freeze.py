import random, csv, collections, itertools
from base import *
rng=random.Random(42)
acc=read(V/'records/accepted.json')
assert acc['status']=='PASS'
for f in ['selected.csv','simscale-pdm-65k.json']:
    assert sha((V/'data'/f).read_bytes())==acc['checksums'][f]
assert read(V.parent/'current.json')['pdm']['sha256']==acc['checksums']['simscale-pdm-65k.json']
roster={x[2]:x for x in read(V/'data/simscale-pdm-65k.json')}
by_parent=collections.defaultdict(list)
with (V/'data/selected.csv').open() as f:
    for r in csv.DictReader(f):
        token=r.pop('child')
        kind,part,tid,file,log,end=roster[token]
        assert kind=='simscale4' and end==11 and part==r['partition'] and log==r['log']
        by_parent[r['parent']].append(dict(token=token, file=file,**r))
assert len(roster)==65000 and len(by_parent)==48582 and max(map(len,by_parent.values()))==2
pairs={p:sorted(rows,key=lambda x:x['steer']) for p,rows in by_parent.items() if {r['steer'] for r in rows}=={'left','right'}}
assert len(pairs)==117
c=[dict(group='C',**r) for p in sorted(pairs) for r in pairs[p]]
src=B/'work/train-full-autolabel'
receipt=read(src/'ACCEPTED.json')
arc=src/'train-labels.jsonl'
h=hashlib.sha256()
with arc.open('rb') as f:
    for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
assert receipt['archive_sha256']==h.hexdigest()
eligible=sorted(d['token'] for d in stream(arc) if d['token'] not in pairs and d['generation_attempts']==1 and d['seed']==seed(d['token']))
pick=set(rng.sample(eligible,300))
refs={r['token']:r for r in stream(arc) if r['token'] in pick}
assert len(refs)==300
a=[dict(group='A',parent=t,**{k:refs[t][k] for k in ['token','frame_index','log_name','trajectory_source','session']}) for t in sorted(refs)]
taken=set(pairs)|pick
b=[]
for main in ['braking','ordinary','obstacle','junction','interaction','curve','recovery']:
    pool=[r for p,rows in by_parent.items() if p not in taken for r in rows if r['main']==main]
    rng.shuffle(pool)
    n=0
    for r in pool:
        if r['parent'] in taken:continue
        b.append(dict(group='B',**r));taken.add(r['parent']);n+=1
        if n==100:break
    assert n==100
rows=a+b+c
rng.shuffle(rows)
assert len({r['token'] for r in rows})==len(rows)==1234
assert len(taken)==1117
dump(DATA/'a64.json',refs)
dump(DATA/'roster.json',rows)
samples=[a[0],b[0],c[0],c[1]]
dump(DATA/'smoke.json',samples)
meta=dict(seed=42,inputs=acc['checksums']['simscale-pdm-65k.json'],archive_sha256=h.hexdigest(),eligible_A=len(eligible),A=len(a),B=collections.Counter(x['main'] for x in b),C_pairs=len(pairs),unique_parents=len(taken),n=len(rows),sha256={f:sha((DATA/f).read_bytes()) for f in ['roster.json','a64.json','smoke.json']})
dump(REC/'freeze.json',meta)
print(meta)
