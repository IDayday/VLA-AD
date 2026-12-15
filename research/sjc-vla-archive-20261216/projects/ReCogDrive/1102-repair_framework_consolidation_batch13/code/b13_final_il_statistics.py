"""Descriptive session-paired intervals from accepted clean IL/PDMS policies."""
from b13_common import *


def main():
    import numpy as np
    base=ROOT/'stage4_il_v1_clean';wf=base/'workflow';main=read(wf/'MAIN_SELECTION.json')
    assert main['status']=='FROZEN_B13_IL_V1_MAIN_BY_REPEATED_TUNE'
    meta=read(base/'DATA.json');ids=np.array(meta['indices']['TEST'])
    sessions=np.array([meta['rows'][int(i)]['session'] for i in ids]);names,assignment=np.unique(sessions,return_inverse=True)
    counts=np.bincount(assignment);draws=np.random.default_rng(20261105).integers(0,len(names),size=(4000,len(names)))
    truth=np.load(read(base/'base/COMPLETE.json')['components_path'],mmap_mode='r')
    baseline=np.asarray(truth[ids,:,0]).mean(1)*100
    def interval(values):
        sums=np.bincount(assignment,weights=values,minlength=len(names))
        sampled=sums[draws].sum(1)/counts[draws].sum(1)
        return np.quantile(sampled,[.025,.975]).tolist()
    core=read(ROOT/'stage2_strength/ACCEPTANCE.json');core_values=[]
    for row in core['results']:
        if row['dose']!='L15' or row['population']!='TEST':continue
        receipt=read(row['source']['path']);payload=np.load(receipt['result']['path'])
        assert np.array_equal(payload['indices'],ids)
        core_values.append(payload['selected_per_noise'].mean(1))
    assert len(core_values)==3
    core_mean=np.stack(core_values).mean(0);assert abs(core_mean.mean()-92.4073918466)<1e-8
    predictions={};rows=[]
    for group in sorted(main['groups'],key=lambda r:r['K']):
        per_model=[];sources=[]
        for model in group['models']:
            source=next(r['source'] for r in model['rows'] if r['main'] and r['population']=='TEST')
            receipt=read(source['path']);payload=np.load(receipt['result']['path'])
            assert np.array_equal(payload['indices'],ids)
            per_model.append(payload['selected_per_noise'].mean(1));sources.append(source)
        values=np.stack(per_model);assert values.shape==(3,len(ids))
        selected=values.mean(0);delta=selected-baseline;predictions[group['K']]=selected
        assert abs(selected.mean()-group['statistics']['TEST']['mean'])<1e-10
        bins=[]
        for label,mask in [('Base<70',baseline<70),('70<=Base<=90',(baseline>=70)&(baseline<=90)),('Base>90',baseline>90)]:
            bins.append(dict(group=label,scenes=int(mask.sum()),mean_delta=float(delta[mask].mean()),
                overall_contribution=float(delta[mask].sum()/len(ids)),
                damaged_fraction_over_model_scene_pairs=float((values[:,mask]-baseline[None,mask]<-1e-8).mean())))
        rows.append(dict(K=group['K'],dose=group['dose'],TEST=float(selected.mean()),Base=float(baseline.mean()),
            delta_Base=float(delta.mean()),delta_Base_session95CI=interval(delta),
            training_seed_SD=float(values.mean(1).std(ddof=1)),
            delta_formal_RL_core=float((selected-core_mean).mean()),delta_formal_RL_core_session95CI=interval(selected-core_mean),
            Base_score_bands=bins,sources=sources))
    for row in rows:
        diff=predictions[row['K']]-predictions[8]
        row.update(delta_selected_K8=float(diff.mean()),delta_selected_K8_session95CI=interval(diff))
    out=ROOT/'resources/FINAL_IL_V1_SESSION_AND_SCORE_BAND_STATS.json'
    atomic(out,dict(status='PASS_CLEAN_IL_V1_ALL_K_SESSION_PAIRED_STATISTICS',time=stamp(),scenes=len(ids),
        sessions=len(names),bootstrap_resamples=4000,rows=rows,source=ref(wf/'MAIN_SELECTION.json'),
        confidence_scope='Conditional on the three trained models per selected K/dose; not training-seed uncertainty; no multiple-comparison correction',
        comparisons_between_selected_workflows_are_not_pure_K_effects=True,
        all_results_reuse_existing_policy_scores=True,no_new_models_or_selection=True),True)
    print('IL_V1_FULL_GRID_STATISTICS_ACCEPTED',[(r['K'],r['TEST'],r['delta_Base']) for r in rows],flush=True)


if __name__=='__main__':main()
