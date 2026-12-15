"""Retain the checked core, then add safe alternatives for underrepresented interactions."""
from common import *
from select3 import quality,utility,report
from source_spacing import case_spacing
from collections import defaultdict
from editpack import stage
from inventory import stats

def expand():
    banned_sessions=banned()
    dest=ROOT/'formal'
    if (dest/'inputs-ready.json').exists():return
    core=list(lines(ROOT/'picked/edits.jsonl'))
    recovery=read(ROOT/'recovery/summary.json')
    pool=list(lines(ROOT/'recovery/accepted.jsonl'))
    if len(pool)!=recovery['accepted']:raise ValueError('Incomplete repair')
    added=[];times=defaultdict(list)
    for r in core:times[r['session']].append((r['t0_us'],r['event']['kind']))
    assigned={r['token'] for r in core}
    if any(quality(r) for r in pool):raise ValueError('Unverified candidate')
    for gap in (4000000,2000000):
        for r in sorted(pool,key=utility,reverse=True):
            if len(core)+len(added)>=4200:break
            if r['token'] in assigned or r['session'] in banned_sessions:continue
            code=r['event']['kind'];t=r['t0_us']
            if any(abs(t-prev)<(7000000 if c==code else gap) for prev,c in times[r['session']]):continue
            assigned.add(r['token']);times[r['session']].append((t,code))
            added.append(dict(r,allocation_spacing_us=gap,terminal_replanned=True))
    exceptions=case_spacing(core+added)
    if not added:raise ValueError('No alternative qualified')
    notify=dict(examined=recovery['probed'],approved=recovery['accepted'],used=len(added),combined=len(core)+len(added),
                by_category=Counter(r['event']['kind'] for r in added),ends_slow=sum(stats(r['poses_local'])['stopped'] for r in added))
    print('SUPPLEMENT',notify,flush=True)
    emit(dest/'additional.jsonl',added)
    save_json(dest/'selection.json',dict(report(core+added),pairs_under_4s=len(exceptions),supplement=notify))
    stage(dest/'additional.jsonl',dest,3,3,previous=ROOT/'render-inputs')
if __name__=='__main__':
    expand()
