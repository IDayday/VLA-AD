"""Prepare finite CPU jobs. Video generation is never invoked by these scripts."""
import argparse
from collections import defaultdict,deque
from itertools import zip_longest
from bisect import insort
from deficit_windows import nearest
from common import *

def alternate(groups):
    return (r for band in zip_longest(*groups) for r in band if r is not None)

def schedule():
    rows=list(lines(ROOT/'reuse.jsonl'))
    other=[r for p in sorted((ROOT/'edits').glob('*.jsonl')) for r in lines(p)]
    all_edits=rows+other
    unique={r['sample_id']:r for r in all_edits}
    assert len(all_edits)==len(unique)
    emit(ROOT/'edited-inputs.jsonl',all_edits)
    print('EDIT',len(all_edits),Counter(r['event']['kind'] for r in all_edits),flush=True)
    taken=defaultdict(list);same=defaultdict(list)
    for c in all_edits:
        insort(taken[c['session']],c['t0_us'])
        insort(same[c['session'],c['event']['kind']],c['t0_us'])
    capacity={c:[] for c in ORDER if (ROOT/'real'/(c+'.jsonl')).is_file()}
    candidates={c:list(lines(ROOT/'real'/(c+'.jsonl'))) for c in capacity}
    # Priority for real-only weaknesses, turns and lateral tasks. Reserve many more
    # candidates than will be used, since native and geometry gates can still reject.
    wanted={c:(850 if GROUP[c]==4 else 485 if GROUP[c]==3 else 200) for c in capacity}
    wanted.update({'V-11':1100,'C-10':1100,'V-7':545,'V-5':590,'C-2':750,'C-5':675,
                   'V-2':540,'V-10':620,'V-3':400,'C-8':95,'C-4':400,'V-9':385,'R-2':235})
    order=sorted(capacity,key=lambda c:len(candidates[c])/wanted[c])
    actual=Counter()
    for gap in (4000000,2000000):
        for row in alternate([candidates[c] for c in order]):
            code=row['event']['kind']
            if len(capacity[code])>=wanted[code]:continue
            session,t=row['session'],row['t0_us']
            if nearest(taken[session],t)<gap or nearest(same[session,code],t)<7e6:continue
            insort(taken[session],t);insort(same[session,code],t)
            capacity[code].append(dict(row,allow_relabel=True,allocation_spacing_us=gap))
            actual[gap]+=1
    selected=list(alternate([capacity[k] for k in order]))
    emit(ROOT/'real-inputs.jsonl',selected)
    save_json(REC/'initial-real-allocation.json',dict(considered=len(selected),by_category={k:len(v) for k,v in capacity.items()},spacing=actual))
    print('REAL',len(selected),actual,flush=True)

if __name__=='__main__':schedule()
