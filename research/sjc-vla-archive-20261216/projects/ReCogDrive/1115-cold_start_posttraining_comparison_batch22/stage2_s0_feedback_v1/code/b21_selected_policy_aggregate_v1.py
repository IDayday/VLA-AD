"""Official full-population mixed-policy EC; never use conditional scores as final scores."""
from b21_native_setup_v1 import *
import argparse,concurrent.futures,pickle,resource


def bounded(function,items,workers=24):
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        iterator=iter(items);pending={}
        for _ in range(2*workers):
            item=next(iterator,None)
            if item is not None:pending[pool.submit(function,item)]=item
        while pending:
            done,_=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                item=pending.pop(future);yield item,future.result()
                following=next(iterator,None)
                if following is not None:pending[pool.submit(function,following)]=following


def records_from_feedback(cfg,index,slot,token):
    import numpy as np
    from navsim.common.enums import SceneFrameType
    group=cfg['name'].removeprefix('B21_');proof=read(ROOT/group/'feedback/v1/K32/formal/cases'/token/'COMPLETE.json')
    assert proof['index']==index and proof['population']=='TRAIN'
    z=np.load(proof['arrays']['path']);fields=['states','weighted_metrics','weighted_weights','multiplicative']
    selected={key:z[key][0,slot].copy() for key in fields}
    frame=SceneFrameType(int(proof['frame_type']));result=[]
    for noise in range(5):
        result.append(dict(token=token,log_name=proof['log_name'],frame_type=frame,start_time=proof['start_time'],valid=True,
            ego_simulated_states=selected['states'][noise],weighted_metrics=selected['weighted_metrics'][noise],
            weighted_metrics_array=selected['weighted_weights'][noise],multiplicative_metrics_prod=float(selected['multiplicative'][noise])))
    return result


def main(a):
    native_setup('selected_policy_aggregate/'+a.population,'v2')
    import numpy as np,pandas as pd
    from nv2_common import sampling
    from nv2_fast_ec import aggregate
    from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping,compute_final_scores
    from b21_pair_worker_v2 import artifact
    cfg=read(a.config);workflow=Path(cfg['workflow_root']);choices=read(a.choices)
    meta=read(NV/'resources/DATA.json');expected=np.asarray(meta['indices'][a.population],np.int64)
    policy_root=Path(a.policy_root) if a.policy_root else workflow/'selected_G_policy'/a.population/'formal'
    if not a.engineering:
        assert not choices['engineering_only']
        if a.population=='TEST':assert read(workflow/'F_FROZEN_SELECTION.json')['uses_TEST'] is False
        if a.population!='TRAIN':assert read(policy_root/'COMPLETE.json')['scenes']==len(expected)
    rows=[];overall=time.perf_counter();overall_cpu=time.process_time()
    for choice_row in choices['rows']:
        epoch=choice_row['epoch'];pack=np.load(choice_row['result']['path'])
        ids=pack['indices'].copy();decisions=pack['choice'].copy();lookup={int(index):j for j,index in enumerate(ids)}
        if a.limit:
            assert a.engineering;ids=ids[:a.limit];decisions=decisions[:a.limit];lookup={int(index):j for j,index in enumerate(ids)}
        if not a.engineering:assert np.array_equal(ids,np.sort(expected))
        start=time.perf_counter();cpu=time.process_time()
        def one(index):
            slot=int(decisions[lookup[int(index)]])
            if a.population=='TRAIN' and not a.engineering:return records_from_feedback(cfg,int(index),slot,meta['rows'][int(index)]['token'])
            token=meta['rows'][int(index)]['token'];proof=read(policy_root/'cases'/token/f'slot{slot:02d}/COMPLETE.json')
            assert proof['slot']==slot and proof['index']==int(index) and proof['population']==a.population
            raw=pickle.loads(Path(proof['raw']['path']).read_bytes());assert len(raw)==5
            return raw
        records=[None]*len(ids)
        for count,(index,values) in enumerate(bounded(one,ids.tolist(),a.workers),1):
            records[lookup[index]]=values
            if count%1024==0:progress(count,len(ids),'B21_exact_mixed_policy_'+a.population+'_E'+str(epoch))
        frame=pd.DataFrame([dict(record,index=int(index),noise=noise) for index,values in zip(ids,records) for noise,record in enumerate(values)])
        folder=workflow/'evaluation'/('engineering_'+a.tag if a.engineering else 'formal')/f'epoch{epoch}'/a.population
        folder.mkdir(parents=True,exist_ok=False);per_noise=[];CSVs=[];adjacent_counts=[]
        for noise in range(5):
            raw=frame[frame.noise==noise].copy();assert len(raw)==len(ids)
            mapping=infer_start_adjacent_mapping(raw);adjacent_counts.append(len(mapping))
            final=compute_final_scores(aggregate(mapping,raw,sampling())).sort_values('index')
            assert np.array_equal(final['index'].to_numpy(),ids) and np.isfinite(final['score']).all()
            path=folder/f'S{noise}.csv';final.to_csv(path,index=False);CSVs.append(ref(path));per_noise.append(final['score'].to_numpy()*100.)
        values=np.asarray(per_noise).T;assert values.shape==(len(ids),5)
        baseline=read(NV/'il_baseline/summary'/a.population/'COMPLETE.json')
        is_full=np.array_equal(ids,np.sort(expected))
        base=baseline['mean5']['IL_BASE'] if is_full else None
        result=artifact(folder/'RESULTS.npz',indices=ids,choice=decisions,selected_per_noise=values)
        value=dict(status='PASS_B21_EXACT_SELECTED_POLICY_FULL_POPULATION' if is_full else 'PASS_B21_ENGINEERING_SELECTED_SUBSET_POLICY',
            time=stamp(),population=a.population,epoch=epoch,scenes=len(ids),ePDMS=float(values.mean()),
            per_noise_ePDMS=values.mean(0).tolist(),Base_ePDMS=base,delta=float(values.mean()-base) if base is not None else None,
            result=result,CSVs=CSVs,adjacent_pairs_per_noise=adjacent_counts,
            original_Base_reference=ref(NV/'il_baseline/summary'/a.population/'COMPLETE.json'),
            choices=ref(a.choices),choice_fixed_for_S0_S4=True,ordinary=True,single_front=True,exact_selected_policy_EC=True,
            selected_TRAIN_raw_states_reused=a.population=='TRAIN' and not a.engineering,
            no_conditional_scores_misreported_as_joint_policy=True,engineering_only=a.engineering,
            cost=dict(wall_seconds=time.perf_counter()-start,CPU_seconds=time.process_time()-cpu,GPU_count=0,
                peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        save(folder/'COMPLETE.json',value);rows.append(ref(folder/'COMPLETE.json'))
    save(workflow/'evaluation'/('engineering_'+a.tag if a.engineering else 'formal')/a.population/'COMPLETE.json',dict(
        status='PASS_B21_ALL_REQUIRED_EPOCHS_OFFICIAL_POPULATION_EVALUATED',time=stamp(),population=a.population,
        rows=rows,engineering_only=a.engineering,cost=dict(wall_seconds=time.perf_counter()-overall,CPU_seconds=time.process_time()-overall_cpu,GPU_count=0)))
    print('B21_FULL_SELECTED_POLICY_EVALUATED',cfg['name'],a.population,[read(r['path'])['ePDMS'] for r in rows],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--choices',required=True)
    p.add_argument('--population',choices=['TRAIN','TUNE','TEST'],default='TUNE');p.add_argument('--policy-root',default='');p.add_argument('--workers',type=int,default=24)
    p.add_argument('--limit',type=int,default=0);p.add_argument('--tag',default='DSW');p.add_argument('--engineering',action='store_true');main(p.parse_args())
