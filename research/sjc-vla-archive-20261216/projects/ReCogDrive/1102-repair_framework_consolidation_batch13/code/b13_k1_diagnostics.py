"""Coverage/selection accounting for the already planned K1 comparison."""
from b13_common import *
from b13_k1_fit import BASE


def decompose(core_oracle,own_oracle,core_selected,own_selected):
    import numpy as np
    arrays=list(map(lambda x:np.asarray(x,np.float64),[core_oracle,own_oracle,core_selected,own_selected]))
    co,oo,cs,os=arrays
    assert all(x.shape==co.shape and np.isfinite(x).all() for x in arrays)
    assert np.min(co-cs)>-1e-8 and np.min(oo-os)>-1e-8
    coverage=float((co-oo).mean());selection=float(((oo-os)-(co-cs)).mean());gap=float((cs-os).mean())
    assert abs(coverage+selection-gap)<1e-9
    return dict(K8_minus_K1=gap,Oracle_coverage_difference=coverage,
        selection_regret_difference=selection,K8_regret=float((co-cs).mean()),K1_regret=float((oo-os).mean()))


def selftest():
    import numpy as np
    co=np.array([100,95,60]);oo=np.array([98,96,60]);cs=np.array([95,90,50]);os=np.array([97,88,55])
    result=decompose(co,oo,cs,os)
    assert abs(result['Oracle_coverage_difference']-1/3)<1e-12
    assert abs(result['K8_minus_K1']+5/3)<1e-12
    return dict(status='PASS_B13_K1_DIAGNOSTIC_ACCOUNTING_SYNTHETIC_ONLY',time=stamp(),result=result,
        no_real_fit_or_evaluation=True)


def analyze(done):
    import numpy as np,pickle
    out=BASE/'DIAGNOSTICS.json'
    if out.exists():
        result=read(out);assert result['source']==ref(BASE/'ACCEPTANCE.json');return result
    meta=read(BASE/'CASES.json');core=read(ROOT/'stage2_strength/ACCEPTANCE.json')
    source=read(ROOT/'stage2_strength/L15/merged/COMPLETE.json')
    truth=np.load(source['components']['path'],mmap_mode='r');populations={}
    for pop in ['TRAIN','TUNE','TEST']:
        ids=np.array(meta['indices'][pop]);scores=np.asarray(truth[ids,...,0]).mean(2)*100;policies=[]
        for row in core['results']:
            if row['dose']!='L15' or row['population']!=pop:continue
            receipt=read(row['source']['path'])
            with np.load(receipt['result']['path']) as z:
                assert np.array_equal(z['indices'],ids);policies.append(z['selected_per_noise'].mean(1))
        assert len(policies)==3
        populations[pop]=dict(ids=ids,base=scores[:,0],core_oracle=scores.max(1),core_selected=np.stack(policies).mean(0))
    variant_rows=[];union={p:v['base'].copy() for p,v in populations.items()}
    inner=read(BASE/'SOURCE_ACCEPTANCE.json');artifact=read(BASE/'fit/ALLTRAIN/BANK.json')['artifact']
    fitted=pickle.loads(Path(artifact['path']).read_bytes());D0=fitted['D0']
    for model in [m for m in done['models'] if m['seed']==20261026]:
        cfg=read(model['config']['path']);feedback=read(cfg['behavior_teacher'])
        raw=np.load(feedback['components_path'],mmap_mode='r');delta=np.load(feedback['delta_path'],mmap_mode='r')
        for pop,v in populations.items():
            values=np.asarray(raw[v['ids'],...,0]);assert values.shape==(len(v['ids']),2,5)
            averaged=values.mean(2)*100;assert np.max(abs(averaged[:,0]-v['base']))<1e-10
            gain=averaged[:,1]-v['base'];best=averaged.max(1);core_good=v['core_oracle']-v['base']>1e-8;good=gain>1e-8
            rms=np.sqrt(np.square(np.asarray(delta[v['ids'],1],np.float64)).mean(1));cap=2*D0*cfg['lambda_fixed']
            union[pop]=np.maximum(union[pop],best)
            variant_rows.append(dict(family=model['family'],dose=model['dose'],population=pop,scenes=len(v['ids']),
                Base_PDMS=float(v['base'].mean()),forced_PDMS=float(averaged[:,1].mean()),forced_delta=float(gain.mean()),
                Oracle_PDMS=float(best.mean()),core_Oracle_PDMS=float(v['core_oracle'].mean()),
                positive_scenes=int(good.sum()),both_positive=int((good&core_good).sum()),
                only_K1_positive=int((good&~core_good).sum()),only_K8_positive=int((~good&core_good).sum()),
                all_five_noise_positive_fraction=float(np.mean(np.all((values[:,1]-values[:,0])>1e-10,axis=1))),
                physical_RMS_quantiles=np.quantile(rms,[0,.25,.5,.9,1]).tolist(),
                at_limit_boundary_fraction=float(np.mean(rms>=cap*(1-1e-5))),limit=cap,
                boundary_fraction_not_an_exact_clipping_event_count=True))
    groups=[]
    for group in done['groups']:
        cfg=read(group['models'][0]['config']['path']);feedback=read(cfg['behavior_teacher']);raw=np.load(feedback['components_path'],mmap_mode='r')
        for pop,v in populations.items():
            selected=[];choices=[]
            for model in group['models']:
                row=next(r for r in model['rows'] if r['main'] and r['population']==pop);receipt=read(row['source']['path'])
                with np.load(receipt['result']['path']) as z:
                    assert np.array_equal(z['indices'],v['ids']);selected.append(z['selected_per_noise'].mean(1));choices.append(z['choice'])
            selected=np.stack(selected);choices=np.stack(choices);values=np.asarray(raw[v['ids'],...,0]).mean(2)*100
            oracle=values.max(1);average=selected.mean(0);delta=selected-v['base'][None];bands=[]
            for name,mask in [('Base<70',v['base']<70),('70<=Base<=90',(v['base']>=70)&(v['base']<=90)),('Base>90',v['base']>90)]:
                change=delta[:,mask];negative=change< -1e-8;positive=change>1e-8
                bands.append(dict(group=name,scenes=int(mask.sum()),mean_delta=float(change.mean()),
                    overall_contribution=float(change.sum()/delta.size),expert_selection_fraction=float((choices[:,mask]>0).mean()),
                    harm_fraction=float(negative.mean()),mean_harm_when_harmed=float(change[negative].mean()) if negative.any() else 0.,
                    positive_contribution=float(np.maximum(change,0).sum()/delta.size),
                    negative_contribution=float(np.minimum(change,0).sum()/delta.size)))
            decomposition=decompose(v['core_oracle'],oracle,v['core_selected'],average)
            assert abs(sum(x['overall_contribution'] for x in bands)-float(delta.mean()))<1e-9
            groups.append(dict(family=group['family'],dose=group['dose'],population=pop,scenes=len(v['ids']),
                PDMS=float(average.mean()),Base_PDMS=float(v['base'].mean()),delta=float(delta.mean()),
                bands=bands,decomposition=decomposition))
    fitting=[]
    for p in sorted((BASE/'fit').glob('*/MLP_W*/U*/COMPLETE.json')):
        d=read(p);fitting.append({k:d.get(k) for k in ['stage','width','parameters','seed','updates',
            'pairs','training_normalized_MSE','held_pair_normalized_MSE']})
    ot=[]
    for stage in ['INNER','ALLTRAIN']:
        d=read(BASE/f'fit/{stage}/analytic/COMPLETE.json');operators=pickle.loads(Path(d['artifact']['path']).read_bytes())['operators']
        for name,op in operators.items():
            if op['kind']=='gaussian_ot':ot.append(dict(stage=stage,name=name,**{k:op[k] for k in ['shrinkage','eigenvalue_floor',
                'covariance_mapping_relative_error','failure_condition']}))
    result=dict(status='PASS_B13_K1_COVERAGE_SELECTION_AND_FIT_ACCOUNTING',time=stamp(),source=ref(BASE/'ACCEPTANCE.json'),
        variants=variant_rows,groups=groups,MLP_fit_checkpoints=fitting,OT_numerics=ot,
        offline_fifteen_variant_union=[dict(population=p,Oracle_PDMS=float(x.mean()),
            explicitly_not_a_K1_policy=True) for p,x in union.items()],
        subgroups_use_Base_five_noise_mean=True,seed_average_is_not_a_deployment_ensemble=True,
        equality='K8_selected-K1_selected=(K8_Oracle-K1_Oracle)+(K1_regret-K8_regret)',
        decomposition_is_score_accounting_not_independent_causal_attribution=True)
    atomic(out,result,True);return result
