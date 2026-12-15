"""Check accelerated proposal screening on held-out scenes with positive, negative and near-gate archives."""
from collections import defaultdict,Counter
from pathlib import Path
import time,hashlib,math,sys
from state import DATA,WORK3,read,write,case,SEEDS
from criteria import evaluate
def prepare():
    root=DATA/'screen/block-holdout';root.mkdir(exist_ok=True)
    old={p.name for p in (DATA/'screen/tree-smoke').iterdir()};l=read(DATA/'ledger-state.json');roster=read(DATA/'roster.json')
    by=defaultdict(list)
    for k,v in l['runs'].items():
        t,n=k.split('/')
        if t not in old:by[t].append((n,v))
    groups=defaultdict(list)
    for t,vs in by.items():
        pos=[n for n,v in vs if v['accepted']];neg=[(n,v) for n,v in vs if not v['accepted'] and v['safe']]
        if not pos or len(neg)<1:continue
        bucket=(roster[t]['group'],roster[t]['old_zero'])
        groups[bucket].append((t,pos,neg))
    for lst in groups.values():lst.sort(key=lambda v:hashlib.sha256(('holdout-v1'+v[0]).encode()).hexdigest())
    chosen=[]
    while len(chosen)<24 and any(groups.values()):
        for g,v in sorted(groups.items()):
            if v:chosen.append(v.pop())
            if len(chosen)>=24:break
    for t,pos,neg in chosen:
        p=root/t
        if (p/'batch.json').exists():continue
        options=[]
        def add(path,tag):
            txt=read(path/'decision.json')['style']['corrected']
            if txt not in {o['text'] for o in options}:options.append(dict(key=tag,text=txt,official=str(path)))
        add(DATA/'jobs'/t/sorted(pos)[0],'positive')
        near=max(neg,key=lambda x:x[1]['mean'])[0];add(DATA/'jobs'/t/near,'near')
        options.append(dict(key='original',text=read(WORK3/'evidence'/t/'ready.json')['reasoning'],official='original'))
        if len(pos)>1:add(DATA/'jobs'/t/sorted(pos)[-1],'positive_alternate')
        write(p/'batch.json',{'token':t,'token_block':4,'batched_noise':True,'options':options})
        (p/'native-tree').touch();write(DATA/'screen-incoming'/f'blockvalidation-{time.time_ns()}-{t}.json',str(p))
    print('held out',len(chosen),flush=True)
def summarize():
    root=DATA/'screen/block-holdout';rows=[];conf=Counter()
    for f in root.glob('*/screen-scores.json'):
        cfg=read(f.with_name('batch.json'));t=cfg['token'];s=read(f)['results'];coords=read(f.with_name('screen-actions.json'))
        assert coords['token_block']==4 and coords['batched_noise']
        for o in cfg['options']:
            if o['official']=='original':
                ref=evaluate(case(t)['scores'],case(t)['scores']);p0=read(WORK3/'evidence'/t/'ready.json')['trajectories']
            else:
                src=Path(o['official']);ref=read(src/'decision.json');p0=read(src/'inference.json')['runs']
            pred=s[o['key']];maxxy=max(math.dist(a[:2],b[:2]) for k,vec in coords['runs'][o['key']].items() for a,b in zip(vec,p0[k]['submitted_trajectory']))
            conf[str((ref['accepted'],pred['accepted']))]+=1
            rows.append(dict(token=t,option=o['key'],official=ref['accepted'],candidate_screen=pred['accepted'],max_xy_m=maxxy))
    write(DATA/'screen/block-holdout.json',dict(n=len(rows),scenes=len({q['token'] for q in rows}),confusion=dict(conf),rows=rows));print(len(rows),conf)
if __name__=='__main__':prepare() if '--prepare' in sys.argv else summarize()
