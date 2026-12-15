"""Refresh concise verified correction examples and retrieve neighbors for review."""
import argparse
from collections import defaultdict
from difflib import SequenceMatcher
from base import *

def refresh():
    known={}
    for t,row in read(WORK3/'history.json').items():
        for c in row['options']:
            if c['accepted']:known.setdefault(t,[]).append(c)
    for p in (WORK3/'jobs').glob('*/*/decision.json'):
        v=read(p)
        if v['accepted']:
            r=read(p.with_name('request.json'))
            known.setdefault(r['token'],[]).append(dict(path=str(p.parent),strategy=r['proposal']['strategy'],**v))
    out=[]
    for t,options in known.items():
        c=min(options,key=lambda o:(abs(o['style']['sentence_delta']),abs(o['style']['token_delta']),-o['mean']))
        e=read(WORK3/'evidence'/t/'ready.json')
        scores=e['scores']; targets={f for f in ('no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound','ego_progress')
                                      if min(r[f] for r in scores.values())<.7}
        out.append(dict(token=t,log=case(t)['scoring']['log_name'],navigation=e['input']['navigation'],targets=sorted(targets),
                        original=c['style']['original'],corrected=c['style']['corrected'],mean=c['mean'],path=c['path']))
    write(WORK3/'verified-examples.json',out)
    print('passing scenes',len(out))
def match(t):
    e=read(WORK3/'evidence'/t/'ready.json')
    targets={f for f in ('no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound','ego_progress') if min(r[f] for r in e['scores'].values())<.7}
    def key(v):
        return (len(targets.intersection(v['targets']))/max(1,len(targets.union(v['targets']))),
                e['input']['navigation']==v['navigation'], SequenceMatcher(None,e['reasoning'],v['original']).ratio())
    for v in sorted([v for v in read(WORK3/'verified-examples.json') if v['token']!=t],key=key,reverse=True)[:4]:
        print(v['token'],v['original'],'=>',v['corrected'],round(v['mean']*100,1))
if __name__=='__main__':
    if len(sys.argv)==1:refresh()
    else:match(sys.argv[1])
