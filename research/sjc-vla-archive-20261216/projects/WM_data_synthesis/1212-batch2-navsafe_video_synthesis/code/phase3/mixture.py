"""Combine verified non-rendered samples with an offline edit reservation; no model training here."""
from collections import defaultdict
from common import *
import numpy as np
from select3 import quality,report
from realcache import write_index
from source_spacing import case_spacing,audit_training_exposures
from camera import HISTORY_INDICES
from geometry import VIEWS

def choose_real(rows,edits,available):
    decisions=defaultdict(list)
    for r in edits:decisions[r['session']].append((r['t0_us'],r['event']['kind']))
    kept=[];dropped=Counter()
    for r in rows:
        key=r['sample_id'];c=r['event']['kind']
        if key not in available:dropped['unavailable']+=1;continue
        status=quality(r)
        if status:dropped[status]+=1;continue
        if r['stage3_source']=='relabel':
            old=np.array(r['original_poses_local']);before=np.linalg.norm(np.diff(old[:,:2],axis=0),axis=1).sum()
            if r['selected']['progress_m']<.5*before or (r['selected']['end_mps']<.5 and r['final_speed']>1.):
                dropped['unexplained_slow_label']+=1;continue
            if abs(r['turn_deg'])>=30 and abs(r['selected']['turn_deg'])<.65*abs(r['turn_deg']):
                dropped['lost_navigation']+=1;continue
        conflict=any(abs(t-r['t0_us'])<(7000000 if kind==c else 2000000) for t,kind in decisions[r['session']])
        if conflict:dropped['spacing']+=1;continue
        decisions[r['session']].append((r['t0_us'],c))
        kept.append(r)
    return kept,dropped

def behaviour(row):
    m=row['selected']
    if m.get('maneuver'):return 'avoid_return' if m['maneuver']['rejoined'] else 'bypass'
    if m['end_mps']<.5:return 'stopped_at_horizon'
    if abs(m['turn_deg'])>30:return 'turn'
    if m['family'] in ('recover','resume','start'):return 'resume'
    if row['event']['kind'] in ('V-6','C-1'):return 'following'
    if row['event']['kind'] in ('V-3','V-10'):return 'lane_change_merge'
    return 'other_motion'

def bounded_mass(base,cap,total):
    if sum(cap)+1e-9<total:raise ValueError('Not enough independent support for target mixture')
    low=0.;hi=1.
    while np.minimum(hi*base,cap).sum()+1e-12<total:hi*=2
    for i in range(75):
        level=.5*(low+hi)
        if np.minimum(level*base,cap).sum()<total:low=level
        else:hi=level
    weights=np.minimum(hi*base,cap)
    return weights*(total/weights.sum())

def weights(rows):
    # Fixed tier mass, softer frequencies within each tier. Protect rare categories
    # from repeat-heavy draws and stop high-volume groups crowding out the others.
    totals=(.4,.4,.2)
    counts=Counter(r['event']['kind'] for r in rows)
    n=len(rows)
    if set(counts)!=set(ORDER):raise ValueError('One or more difficulty groups have no usable examples')
    masses={}
    for i,q in enumerate(totals):
        codes=[c for c in ORDER if tier(c)==i]
        sizes=np.array([counts[c] for c in codes])
        caps=np.minimum(.06,3*sizes/n)
        masses.update(zip(codes,bounded_mass(sizes**.16,caps,q)))
    cells=Counter((r['event']['kind'],bool(r['actors']),behaviour(r),r['map']) for r in rows)
    base=np.array([cells[r['event']['kind'],bool(r['actors']),behaviour(r),r['map']]**(-.25) for r in rows])
    simulated=np.array([bool(r['actors']) for r in rows])
    members={c:np.array([i for i,row in enumerate(rows) if row['event']['kind']==c]) for c in ORDER}
    def allocate(bias):
        w=np.empty(n)
        prior=base*np.where(simulated,bias,1.)
        for c,indices in members.items():
            w[indices]=bounded_mass(prior[indices],np.full(len(indices),3/n),masses[c])
        return w
    left,right=-8.,8.
    for _ in range(28):
        mid=(left+right)/2
        w=allocate(np.exp(mid))
        if w[simulated].sum()<.4:left=mid
        else:right=mid
    return w

def sampling(rows,out):
    w=weights(rows)
    distribution=defaultdict(Counter);profiles=[]
    for p,r in zip(w,rows,strict=True):
        c=r['event']['kind']
        item=dict(sample_id=r['sample_id'],category=c,source=r['stage3_source'],tier=tier(c)+1,
                  origin=r['origin'],behaviour=behaviour(r),world_model=bool(r['actors']),mass=float(p))
        profiles.append(item)
        for attr in ('category','tier','source','behaviour','world_model','origin'):distribution[attr][str(item[attr])]+=float(p)
    emit(out/'sampling-pool.jsonl',profiles)
    preview=np.random.default_rng(20261121).choice(len(rows),size=len(rows),p=w)
    save_json(out/'sampling.json',dict(status='PREVIEW_ONLY',trained=False,proposal=distribution,
            max_weight_ratio=float(w.max()*len(w)),draws=len(rows),preview_unique=len(set(preview)),
            preview_wm=int(sum(bool(rows[i]['actors']) for i in preview)),
            note='Targets for the added data only. Recompute after render QA. No training steps executed.'))

def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('selection',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    out=a.out.resolve();out.mkdir(exist_ok=True,parents=True)
    selection=a.selection.resolve()
    if selection==ROOT/'picked/edits.jsonl' and (ROOT/'recovery/config.json').is_file():
        if not (ROOT/'formal/inputs-ready.json').is_file():
            raise RuntimeError('Pending second-choice expert preflight. Run phase3/supplement before release.')
        selection=ROOT/('conditioned' if (ROOT/'conditioned/inputs-ready.json').exists() else 'formal')/'edits.jsonl'
    ed=list(lines(selection))
    pool=list(lines(ROOT/'drivers/accepted.jsonl'))
    invalid={r['key'] for r in read(REC/'real-camera-checks.json')['errors']}
    real,dropped=choose_real(pool,ed,{r['sample_id'] for r in pool}-invalid)
    joint=ed+real
    if len({r['token'] for r in joint})!=len(joint) or banned()&{r['session'] for r in joint}:raise ValueError('Leakage')
    # Recompute the maximal preferred tier greedily on each log after filtering.
    by_session=defaultdict(list)
    for r in joint:by_session[r['session']].append(r)
    for group in by_session.values():
        previous=-10**15
        for r in sorted(group,key=lambda x:x['t0_us']):
            primary=r['t0_us']>=previous+4000000
            r['allocation_spacing_us']=4000000 if primary else 2000000
            if primary:previous=r['t0_us']
    exceptions=case_spacing(joint)
    records=write_index(real,out/'real-index')
    if len(records)!=len(real):raise ValueError('Missing raw-camera paths in release')
    bounds={r['sample_id']:(r['start_us'],r['end_us']) for r in records}
    for key in set(k for pair in exceptions for k in pair['sample_ids'])-bounds.keys():
        values=[]
        for cam in VIEWS:
            times=read(TASK/'data/staged'/key/(cam+'.json'))['capture_us']
            values.extend(times[i] for i in HISTORY_INDICES)
        bounds[key]=min(values),max(values)
    gaps=audit_training_exposures(exceptions,bounds)
    save_json(out/'spacing.json',gaps)
    emit(out/'eligible-real.jsonl',real)
    emit(out/'combined.jsonl',joint)
    sampling(joint,out)
    save_json(out/'preparation.json',dict(status='REAL_INDEX_AND_WM_INPUTS',render_folder=selection.parent.name if selection.parent.name in ('formal','conditioned') else 'render-inputs',
        real=report(real),edits=report(ed),all=report(joint),
        real_exclusions=dropped,unique_tokens=len(joint),sessions=len(by_session),pairs_under_4s=len(gaps),
        min_exposure_gap_us=min((x['training_exposure_gap_us'] for x in gaps),default=None),
        origin=Counter(r['origin'] for r in joint),trained=False,submitted=False))
    print('MIXTURE',len(ed),len(real),len(joint),flush=True)
if __name__=='__main__':main()
