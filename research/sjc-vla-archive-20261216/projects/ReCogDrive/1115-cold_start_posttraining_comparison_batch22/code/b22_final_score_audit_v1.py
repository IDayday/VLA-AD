"""Independent score/identity/cohort audit. Does not declare cost/report delivery complete."""
from b22_common_v1 import *
import argparse,csv,collections

def baseline(pop,meta):
    import numpy as np
    source=NV/'il_baseline/summary'/pop/'COMPLETE.json';record=read(source);ids=meta['indices'][pop];lookup={i:j for j,i in enumerate(ids)}
    scores=np.full((len(ids),5),np.nan,np.float64);sources=[]
    for row in record['rows']:
        f=Path(row['CSV']['path']);assert sha(f)==row['CSV']['sha256'];seen=set()
        with f.open() as stream:
            for r in csv.DictReader(stream):
                i=int(r['index']);assert i in lookup and i not in seen and r['token']==meta['rows'][i]['token'];seen.add(i)
                scores[lookup[i],row['noise']]=float(r['score'])*100
        assert seen==set(ids);sources.append(row['CSV'])
    assert np.isfinite(scores).all()
    expected=read(ROOT/'manifests/COMMON_IL_BASE_REFERENCE_V1.json')['scores'][pop]
    assert abs(float(scores.mean())-expected)<1e-8
    return scores,sources

def population_result(pop,selected,group,meta,common):
    import numpy as np
    ids=meta['indices'][pop];base,base_sources=common
    if not selected.get('weights'):scores=base.copy();source=ref(ROOT/'manifests/COMMON_IL_BASE_REFERENCE_V1.json')
    elif pop=='TUNE':
        source=selected['TUNE'];d=read(source['path']);data=np.load(d['scores']['path']);assert np.array_equal(data['indices'],np.asarray(ids))
        assert d['weights']==selected['weights'];scores=data['scores']
    else:
        path=ROOT/'evaluation'/group/('FINAL_'+selected['weights']['sha256'][:12]+'_'+pop)/'official_v2/COMPLETE.json'
        d=read(path);assert d['status']=='PASS_B22_FULL_OFFICIAL_V2_POLICY_SCORES' and d['population']==pop
        assert d['weights']==selected['weights'] and d['scenes']==len(ids)
        data=np.load(d['scores']['path']);assert np.array_equal(data['indices'],np.asarray(ids));scores=data['scores'];source=ref(path)
        assert abs(float(scores.mean())-d['mean_ePDMS'])<1e-9
    assert scores.shape==base.shape and np.isfinite(scores).all()
    value=scores.mean(1);refvalue=base.mean(1);delta=value-refvalue;groups=[]
    for label,mask in [('Base<70',refvalue<70),('70<=Base<=90',(refvalue>=70)&(refvalue<=90)),('Base>90',refvalue>90)]:
        n=int(mask.sum());groups.append(dict(group=label,scenes=n,population_fraction=n/len(ids),
            delta=float(delta[mask].mean()) if n else None,contribution=float(delta[mask].sum()/len(ids)),
            decline_fraction=float((delta[mask]<-1e-8).mean()) if n else None))
    assert abs(sum(g['contribution'] for g in groups)-float(delta.mean()))<1e-10
    sessions=collections.defaultdict(list)
    for i,diff in zip(ids,delta):sessions[meta['rows'][i]['session']].append(float(diff))
    sums=np.asarray([sum(v) for v in sessions.values()]);counts=np.asarray([len(v) for v in sessions.values()]);rng=np.random.default_rng(20261115);boot=[]
    for _ in range(2000):
        ix=rng.integers(len(sums),size=len(sums));boot.append(float(sums[ix].sum()/counts[ix].sum()))
    return dict(population=pop,scenes=len(ids),ePDMS=float(scores.mean()),per_noise=scores.mean(0).tolist(),
        Base_ePDMS=float(base.mean()),delta_Base=float(delta.mean()),cohorts=groups,
        cohort_definition='Base five-noise mean, distinct from BAL S0 mining labels',
        session_bootstrap_95_percent=np.quantile(boot,[.025,.975]).tolist(),bootstrap_repeats=2000,
        bootstrap_not_training_seed_uncertainty=True,source=source,Base_sources=base_sources,
        Base_common_analysis_not_NAT_training_preparation=True)

def main(group):
    import numpy as np
    final=ROOT/'selection'/group/'FINAL_SELECTION_V1.json'
    if not final.exists():return
    selection=read(final);assert selection['status']=='FROZEN_B22_BUDGET_AND_SUFFICIENT_REPRESENTATIVES'
    assert selection['all_prescribed_full_TUNE_accepted'] and not selection['TEST_used_for_selection']
    target=ROOT/'acceptance'/group/'FINAL_SCORES_V1.json'
    if target.exists():return
    roles=['budget_selected','budget_best_updated','sufficient_selected','sufficient_best_updated']
    for role in roles:
        row=selection[role]
        if row.get('weights'):
            for pop in ['TRAIN','TEST']:
                path=ROOT/'evaluation'/group/('FINAL_'+row['weights']['sha256'][:12]+'_'+pop)/'official_v2/COMPLETE.json'
                if not path.exists():return
    meta=read(ROOT/'manifests/DATA_V2.json');common={p:baseline(p,meta) for p in ['TRAIN','TUNE','TEST']};rows=[]
    for role in roles:
        row=selection[role];values=[population_result(pop,row,group,meta,common[pop]) for pop in ['TRAIN','TUNE','TEST']]
        assert abs(values[1]['ePDMS']-row['ePDMS'])<1e-8
        rows.append(dict(role=role,update=row['update'],weights=row.get('weights'),public_E0_fallback=not bool(row.get('weights')),metrics=values))
    save(target,dict(status='PASS_B22_FROZEN_SELECTION_AND_FULL_SCORES_COST_AUDIT_STILL_SEPARATE',time=stamp(),group=group,
        rows=rows,selection=ref(final),all_required_population_coverage=True,
        no_TEST_control_of_training_or_selection=True,NAT_common_analysis_cost_not_reallocated_to_training=True,
        not_a_complete_cost_or_report_delivery=True))
    print('B22_FINAL_SCORES_INDEPENDENTLY_ACCEPTED',group,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',required=True);main(p.parse_args().group)
