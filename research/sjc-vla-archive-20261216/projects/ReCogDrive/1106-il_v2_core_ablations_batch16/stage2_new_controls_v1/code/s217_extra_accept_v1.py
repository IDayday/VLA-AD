"""Independent complete ordinary policy and matched-exposure acceptance."""
from s215_common_v1 import *
import numpy as np
def main():
    setup('S217_matched_extra_accept','metric');baseline=read(B16/'resources/NEW_BASELINE.json');meta=read(NV/'resources/DATA.json')
    extra=read(ROOT/'S217_score_aux/inputs_v1/COMPLETE.json');n=extra['scenes']
    fb=read(baseline['feedback']['path']);terms=np.load(fb['arrays']['terms'],mmap_mode='r');edges=np.load(fb['arrays']['edge'],mmap_mode='r');previous=np.load(fb['previous'])
    sys.path.insert(0,str(B16/'frozen/train_v1'));from b13_v2_policy_math import compose
    from s218_accept_v1 import interval,expected_proxy
    main_run=Path(baseline['scorer']['path']).parents[1];records=[];result_sets={}
    for kind in ['REAL_EXTRA','SYN_EXTRA']:
        config=ROOT/'S217_score_aux/configs'/(kind+'_v2.json');cfg=read(config)
        run=Path(cfg['workflow_root'])/'scorers'/cfg['name']/'formal';d=read(run/'COMPLETE.json');init=read(run/'INITIALIZATION.json')
        assert not d['engineering_only'] and d['extra_steps_added']==0 and d['main_updates']==5364
        assert d['no_A3_training'] and init['no_A3_training'];assert init['beta']==.25
        assert init['behavior_prediction']==read(main_run/'INITIALIZATION.json')['behavior_prediction']
        assert init['extra_inputs']==ref(ROOT/'S217_score_aux/inputs_v1/COMPLETE.json')
        assert cfg['no_synthetic']==(kind=='REAL_EXTRA')
        for epoch in range(1,5):
            row=read(run/f'epoch{epoch}/COMPLETE.json');assert row['exposed']==85813 and row['extra_exposed']==n
            assert row['distributed_world']==16 and row['all_rank_weights_equal']
        selection=read(run/'SELECTION.json');assert not selection['uses_TEST'];epoch=selection['epoch'];rows=[]
        result_sets[kind]={}
        for pop in ['TRAIN','TUNE','TEST']:
            path=run/f'epoch{epoch}/evaluation'/pop/'COMPLETE.json';r=read(path);assert ref(r['result']['path'])==r['result'];z=np.load(r['result']['path'])
            ids=z['indices'];assert np.array_equal(ids,np.asarray(meta['indices'][pop]));assert np.array_equal(z['choice'],z['scores'].argmax(1))
            err=float(abs(expected_proxy(z['component_logits'],'S6')-z['scores']).max());assert err<.003
            lookup={int(i):j for j,i in enumerate(ids)};p=np.asarray([lookup.get(int(previous[i]),-1) for i in ids])
            v=compose(np.asarray(terms[ids]),np.asarray(edges[ids]),p,z['choice']);b=compose(np.asarray(terms[ids]),np.asarray(edges[ids]),p,np.zeros(len(ids),int))
            assert np.array_equal(v,z['selected_per_noise']) and np.array_equal(b,z['Base_per_noise']);assert abs(v.mean()-r['ePDMS'])<1e-10
            m=np.load(read(main_run/f'epoch{baseline["epoch"]}/evaluation'/pop/'COMPLETE.json')['result']['path'])
            assert np.array_equal(b,m['Base_per_noise']);result_sets[kind][pop]=(ids,v,b)
            result=dict(population=pop,scenes=len(ids),ePDMS=float(v.mean()),Base_ePDMS=float(b.mean()),delta=float((v-b).mean()),
                delta_main=float((v-m['selected_per_noise']).mean()),per_noise=v.mean(0).tolist(),
                intervention_rate=float((z['choice']!=0).mean()),proxy_error=err,source=ref(path))
            if pop=='TEST':result['paired_main']=interval((v-m['selected_per_noise']).mean(1),ids,meta)
            rows.append(result)
        records.append(dict(kind=kind,epoch=epoch,weights=ref(run/f'epoch{epoch}/weights.pt'),metrics=rows,initialization=ref(run/'INITIALIZATION.json')))
    comparison=[]
    for pop in ['TRAIN','TUNE','TEST']:
        ids,syn,b=result_sets['SYN_EXTRA'][pop];ri,real,rb=result_sets['REAL_EXTRA'][pop];assert np.array_equal(ids,ri) and np.array_equal(b,rb)
        comparison.append(dict(population=pop,SYN_minus_REAL=float((syn-real).mean()),
            paired=interval((syn-real).mean(1),ids,meta)))
    save(ROOT/'S217_score_aux/ACCEPTANCE_V1.json',dict(status='PASS_S217_MATCHED_REAL_AND_SYNTHETIC_EXTRA_F_FULL_POLICIES',
        rows=records,comparisons=comparison,inputs=ref(ROOT/'S217_score_aux/inputs_v1/COMPLETE.json'),
        beta=.25,main_exposure_per_epoch=85813,extra_exposure_per_epoch=n,epochs=4,optimizer_steps=5364,
        fixed_main_A3=baseline['auxiliary'],unchanged_Oracle_feedback=baseline['feedback'],
        only_extra_component_BCE=True,no_extra_ranking=True,no_online_synthetic_input_or_branch=True,
        no_automatic_main_replacement=True))
    print('S217_MATCHED_EXTRA_COMPLETE_SCIENTIFIC_ACCEPTANCE',[(r['kind'],r['metrics'][-1]['ePDMS']) for r in records],comparison[-1],flush=True)
if __name__=='__main__':main()
