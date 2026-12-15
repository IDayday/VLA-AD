"""Seal ordered inputs and official predecessors for a training-side confirmation or full NAVTEST."""
import argparse
from collections import defaultdict
from pathlib import Path
from checkpoint import TASK,read,save,digest,checked

BASE=TASK.parent/'1121-first-baselines/work/navsim/formal'
def prepare(stage):
    split='train' if stage=='confirm768' else 'test'
    case_map=defaultdict(list)
    for p in sorted(BASE.glob(f'*-edge-single-{split}-*/plan.json')):
        data=read(p);ranks=data['ranks']
        for i,c in enumerate(data['cases']):
            case_map[c['log_name']].append(dict(c,prediction=str(p.parent/f'rank-{i%ranks:02}'/'predictions'/f'{i//ranks:06}.json')))
    if stage=='confirm768':
        requested=read(checked('v008-original-residual')/'training/confirm.json')
        tokens={r['token'] for r in requested}
        fit_sessions=set(read(checked('v008-original-residual')/'training/split.json')['train']['sessions'])
        assert len(tokens)==768 and not fit_sessions.intersection(r['log_name'].rsplit('_',2)[0] for r in requested)
    else:tokens={c['token'] for rows in case_map.values() for c in rows}
    groups=[[] for _ in range(4 if stage=='confirm768' else 12)]
    selected={}
    for log,entries in case_map.items():
        ordered=sorted(entries,key=lambda c:c['frame_index'])
        endpoint={i for i,c in enumerate(ordered) if c['token'] in tokens}
        needed=endpoint | {i-1 for i in endpoint if i>0}
        if needed:selected[log]=[dict(ordered[i],endpoint=i in endpoint) for i in sorted(needed)]
    for log,entries in sorted(selected.items(),key=lambda kv:(-len(kv[1]),kv[0])):
        min(groups,key=len).extend(entries)
    assert sum(c['endpoint'] for g in groups for c in g)==len(tokens)
    out=TASK/'records/v008-original-residual'/stage/'inputs'
    out.mkdir(parents=True,exist_ok=True)
    for i,g in enumerate(groups):
        p=out/f'part-{i:02}.json'
        if p.exists() and read(p)!=g:raise ValueError('Existing manifest mismatch')
        if not p.exists():save(p,g)
    receipt=dict(stage=stage,split=split.upper(),endpoints=len(tokens),observations=sum(map(len,groups)),logs=len(selected),
                 sessions=len({log.rsplit('_',2)[0] for log in selected}),parts={p.name:digest(p) for p in sorted(out.glob('part-*.json'))})
    save(out/'MANIFEST.json',receipt)
    print(stage,receipt['endpoints'],receipt['observations'],receipt['sessions'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['confirm768','fulltest']);prepare(p.parse_args().stage)
