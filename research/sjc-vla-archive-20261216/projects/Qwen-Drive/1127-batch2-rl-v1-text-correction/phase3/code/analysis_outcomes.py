"""Describe which score ceiling was reached within actually tested corrections."""
from collections import Counter
from statistics import mean,median
from base import *

def analyze(rows):
    history=read(WORK3/'history.json')
    reasons=Counter();targets=Counter();details={};cost=Counter(); strata={}
    for r in rows:
        if r['label'] not in ('A1','A2'):continue
        t=r['token']; b=case(t)['scores'];opts={}; best_by_seed={}
        for o in history.get(t,{}).get('options',[]):
            opts[o['style']['corrected']]=o
        for f in (WORK3/'jobs'/t).glob('*/decision.json'):
            v=read(f); opts[v['style']['corrected']]=v
            cost['phase3_candidate_texts']+=1
        assert opts, t
        nc=any(s['no_at_fault_collisions']<1 for s in b.values())
        dac=any(s['drivable_area_compliance']<1 for s in b.values())
        ttc=any(s['time_to_collision_within_bound']<1 for s in b.values())
        bucket=('nc_and_dac' if nc and dac else 'nc' if nc else 'dac' if dac else 'ttc' if ttc else 'other')
        group=strata.setdefault(bucket,Counter()); group['scenes']+=1;group['accepted']+=r['accepted']
        for k,baseline in b.items():
            safe=[o['scores'][k] for o in opts.values() if all(o['scores'][k][f]>=baseline[f] for f in ('no_at_fault_collisions','drivable_area_compliance'))]
            best_by_seed[k]=max([s['score'] for s in safe]+[0])
        ceiling=mean(best_by_seed.values())
        if not r['accepted']:
            if ceiling<.7-1e-12 or sum(v>=.7 for v in best_by_seed.values())<2:
                reasons['per_seed_ceiling_insufficient']+=1
                reason='per_seed_ceiling_insufficient'
            else:
                reasons['per_seed_ceiling_possible_no_single_text']+=1
                reason='per_seed_ceiling_possible_no_single_text'
            best_safe=max([o['mean'] for o in opts.values() if o['safe']]+[0])
            reasons['some_seed_never_nonzero']+=any(v==0 for v in best_by_seed.values())
            reasons['safe_mean_reached_70']+=best_safe>=.7
            reasons['two_safe_seeds_reached_70']+=any(o['safe'] and sum(v['score']>=.7 for v in o['scores'].values())>=2 for o in opts.values())
            for field in ('drivable_area_compliance','no_at_fault_collisions','time_to_collision_within_bound'):
                if any(all(o['scores'][k][field]==0 for o in opts.values()) for k in b):
                    targets[field]+=1
            details[t]={'reason':reason,'tested':len(opts),'best_safe_mean':best_safe,'per_seed_upper':best_by_seed,'upper_mean':ceiling}
    return dict(reasons=reasons,persistent_zero_subscores=targets,failed=details,cost=cost,baseline_strata=strata)

if __name__=='__main__':
    a=read(WORK3/'acceptance.json')
    write(WORK3/'outcomes.json',analyze(a['rows']))
