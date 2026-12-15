"""Independent numerical / identity acceptance, tied AUX readouts and full policy EC."""
from s215_common_v1 import *
import numpy as np
EXTRA=ROOT/'S218_v2_component_alignment'
def expected_proxy(logits,readout):
    p=-np.logaddexp(0.,-np.asarray(logits,np.float64))
    if readout=='S6':return 10*p[...,0]+13*p[...,1]+6*p[...,4]+np.logaddexp.reduce(p[...,[2,3,5]]+np.log([14.,15.,2.]),-1)-np.log(31.)
    return p[...,0]+p[...,1]+p[...,4]+p[...,6]+np.logaddexp.reduce(p[...,[3,2,7,5]]+np.log([5.,5.,2.,2.]),-1)-np.log(14.)

def interval(values,indices,meta):
    sessions=np.asarray([meta['rows'][int(i)]['session'] for i in indices]);unique,inverse=np.unique(sessions,return_inverse=True)
    sums=np.bincount(inverse,weights=values);counts=np.bincount(inverse);rng=np.random.default_rng(20261108)
    samples=[]
    for _ in range(2000):
        draw=rng.integers(0,len(unique),len(unique));samples.append(float(sums[draw].sum()/counts[draw].sum()))
    return dict(mean=float(np.mean(values)),session_bootstrap_95=np.quantile(samples,[.025,.975]).tolist(),sessions=len(unique),replicates=2000)

def main(seed):
    setup('S218_accept','metric');baseline=read(B16/'resources/NEW_BASELINE.json');meta=read(NV/'resources/DATA.json')
    assert ref(B16/'resources/NEW_BASELINE.json')==read(EXTRA/'EXECUTION_SCOPE_V1.json')['baseline']
    fb=read(baseline['feedback']['path']);terms=np.load(fb['arrays']['terms'],mmap_mode='r');edge=np.load(fb['arrays']['edge'],mmap_mode='r')
    prev=np.load(fb['previous']);conditional=np.load(fb['arrays']['conditional_marginal'],mmap_mode='r').mean(2)
    sys.path.insert(0,str(B16/'frozen/train_v1'));from b13_v2_policy_math import compose
    labels=read(EXTRA/'labels_v2/merged/COMPLETE.json');extra=np.load(labels['mean5'],mmap_mode='r');valid=np.load(labels['mean5_valid'],mmap_mode='r')
    main_run=Path(baseline['scorer']['path']).parents[1]
    aux=EXTRA/f'workflow/scorers/AUX8_S{seed}/formal';joint=EXTRA/f'workflow/scorers/JOINT8_S{seed}/formal'
    se_aux=read(aux/'SELECTION.json');se_joint=read(joint/'SELECTION.json')
    assert se_aux['readout']=='S6' and se_aux['R2_forced_to_R1_epoch'] and not se_aux['uses_TEST']
    assert se_joint['readout']=='Q8' and not se_joint['uses_TEST']
    for run in [aux,joint]:
        done=read(run/'COMPLETE.json');assert not done['engineering_only'] and done['updates']==5364 and done['distributed_world']==16
        init=read(run/'INITIALIZATION.json');assert init['no_A3_training'] and init['old_modules_preserved_before_training']
        assert init['new_head_initialization_did_not_advance_original_RNG'] and init['A3']==baseline['auxiliary']
        assert init['labels']==ref(EXTRA/'labels_v2/merged/COMPLETE.json')
        for epoch in range(1,5):
            r=read(run/f'epoch{epoch}/COMPLETE.json');assert r['exposed']==85813 and r['formal_updates']==epoch*1341
            assert r['all_rank_weights_equal'] and r['distributed_world']==16
    a_init=read(aux/'INITIALIZATION.json');j_init=read(joint/'INITIALIZATION.json')
    for key in ['native_DrivoR','original_module_hashes','old_head_hashes','frozen_hashes','new_TRAIN_means','pair_scale','behavior_prediction']:
        assert a_init[key]==j_init[key],key
    rows=[]
    definitions=[('R0',main_run,baseline['epoch'],'S6'),('R1',aux,se_aux['epoch'],'S6'),('R2',aux,se_aux['epoch'],'Q8'),('R3',joint,se_joint['epoch'],'Q8')]
    for name,run,epoch,readout in definitions:
        metrics=[]
        for pop in ['TRAIN','TUNE','TEST']:
            path=run/f'epoch{epoch}/evaluation'
            if name!='R0':path=path/readout
            path=path/pop/'COMPLETE.json';d=read(path);assert ref(d['result']['path'])==d['result']
            z=np.load(d['result']['path']);ids=z['indices'];assert np.array_equal(ids,np.asarray(meta['indices'][pop]))
            logits=z['component_logits'];expected=expected_proxy(logits,readout)
            err=float(np.max(abs(expected-z['scores'])));assert err<.003,(name,pop,err)
            assert np.array_equal(z['choice'],z['scores'].argmax(1))
            lookup={int(i):j for j,i in enumerate(ids)};p=np.asarray([lookup.get(int(prev[i]),-1) for i in ids])
            v=compose(np.asarray(terms[ids]),np.asarray(edge[ids]),p,z['choice'])
            b=compose(np.asarray(terms[ids]),np.asarray(edge[ids]),p,np.zeros(len(ids),int))
            assert np.array_equal(v,z['selected_per_noise']) and np.array_equal(b,z['Base_per_noise'])
            assert abs(float(v.mean())-d['ePDMS'])<1e-10
            main_path=main_run/f'epoch{baseline["epoch"]}/evaluation'/pop/'COMPLETE.json';main_z=np.load(read(main_path)['result']['path'])
            assert np.array_equal(b,main_z['Base_per_noise'])
            c=z['choice'];truth=conditional[ids];selected=truth[np.arange(len(ids)),c];best=truth.max(1);base_cond=truth[:,0]
            group_mean=b.mean(1);high=group_mean>=90;low=group_mean<70
            r=dict(population=pop,scenes=len(ids),ePDMS=float(v.mean()),Base_ePDMS=float(b.mean()),
                delta=float((v-b).mean()),delta_main=float((v-main_z['selected_per_noise']).mean()),
                per_noise=v.mean(0).tolist(),intervention_rate=float((c!=0).mean()),
                harmful_interventions=int(((c!=0)&(selected<base_cond-1e-8)).sum()),
                missed_positive_opportunity=int(((c==0)&(best>base_cond+1e-8)).sum()),
                conditional_regret=float((best-selected).mean()),
                high_Base_scenes=int(high.sum()),high_Base_delta=float((v-b)[high].mean()) if high.any() else None,
                low_Base_scenes=int(low.sum()),low_Base_delta=float((v-b)[low].mean()) if low.any() else None,
                proxy_max_error=err,full_policy_EC_reconstruction_error=0.,source=ref(path))
            if name!='R0':
                probability=1/(1+np.exp(-logits[...,6:].astype(float)));y=np.asarray(extra[ids]);m=np.asarray(valid[ids]);details=[]
                for h in range(2):
                    yy=y[...,h];mm=m[...,h];pp=probability[...,h];full=mm.all(1);var=np.zeros(len(ids),bool);var[full]=np.ptp(yy[full],axis=1)>0
                    details.append(dict(head=['TLC','LK'][h],valid=int(mm.sum()),MAE=float(abs(pp[mm]-yy[mm]).mean()),
                        Brier=float(((pp[mm]-yy[mm])**2).mean()),failure_or_partial_labels=int((yy[mm]<1).sum()),
                        failure_MAE=float(abs(pp[mm&(yy<1)]-yy[mm&(yy<1)]).mean()) if (mm&(yy<1)).any() else None,
                        candidate_variation_scenes=int(var.sum()),
                        variation_scene_MAE=float(abs(pp[var]-yy[var]).mean()) if var.any() else None,
                        false_failure_predictions=int(((pp<.5)&(yy==1)&mm).sum())))
                r['extra_head_diagnostics']=details
            if pop=='TEST':
                r['paired_vs_Base']=interval((v-b).mean(1),ids,meta)
                r['paired_vs_main']=interval((v-main_z['selected_per_noise']).mean(1),ids,meta)
            metrics.append(r)
        rows.append(dict(row=name,epoch=epoch,readout=readout,weight=ref(run/f'epoch{epoch}/weights.pt'),metrics=metrics))
    assert rows[1]['epoch']==rows[2]['epoch'] and rows[1]['weight']==rows[2]['weight']
    save(EXTRA/f'REPEATS/S{seed}/ACCEPTANCE_V1.json',dict(status='PASS_S218_FOUR_ORDINARY_ROWS_FULL_COHORT_AND_EPOCH_BINDING',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),F_training_seed=seed,fixed_A3_seed=20261027,reference_R0_is_same_frozen_seed27_F=True,rows=rows,labels=ref(EXTRA/'labels_v2/merged/COMPLETE.json'),
        baseline=ref(B16/'resources/NEW_BASELINE.json'),same_R1_R2_weight_and_epoch=True,Oracle_unchanged=baseline['feedback'],
        no_A3_training=True,no_extra_G_generation=True,selection_uses_TUNE_only=True,
        R2_minus_R1_interpretation='new heads plus changed structured score composition, not isolated head count'))
    print('S218_FULL_FOUR_ROW_SCIENTIFIC_ACCEPTANCE',[(r['row'],r['metrics'][-1]['ePDMS']) for r in rows],flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);main(p.parse_args().seed)
