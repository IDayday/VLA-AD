"""DSW CPU semantic checks of the native IL supplement, never a queue task."""
from b13_common import *
import argparse,math


def review(a):
    import numpy as np
    config=Path(a.config).resolve();assert config.is_relative_to(ROOT/'supplement_20261106_e2e')
    cfg=read(config);assert cfg['base_family']=='IL_V2' and cfg['K'] in [1,10] and cfg['teacher_count']==32768
    candidates=cfg['K']+1
    wf=Path(cfg['workflow_root']);calls=0 if cfg.get('auxiliary_kind')=='TOKEN_READOUT' else 3
    destination=config.parent.parent/'engineering/workflows'/cfg['name']/(a.mode+'.json')
    if destination.exists():assert read(destination)['config']==ref(config);print('SUPPLEMENT_REVIEW_ALREADY_SAVED',cfg['name'],a.mode,flush=True);return
    result=dict(status='PASS_B13_IL_SUPPLEMENT_'+a.mode,time=stamp(),config=ref(config),expected_calls=calls,source=ref(__file__))
    if a.mode.startswith('A_'):
        root=wf/'runs'/cfg['name']/'formal';checks=[]
        for epoch in range(1,5):
            folder=root/f'epoch{epoch}'
            if a.mode=='A_COMPLETE':
                done=read(folder/'COMPLETE.json');ranks=[read(folder/f'rank{r:02d}_FINAL.json') for r in range(16)]
                assert not done['engineering_only'] and done['exposed']==32768 and done['calls']==calls
                assert len({r['weights_sha256'] for r in ranks})==1 and any(row['gradient']>0 for row in done['trace'])
                assert ref(done['weights']['path'])==done['weights'];checks.append(dict(epoch=epoch,exposed=32768,all16_rank_weights_equal=True))
            elif (folder/'LIVE.json').exists():
                live=read(folder/'LIVE.json');assert live['calls']==calls and 0<live['step']<=live['total'] and live['gradient']>0
                assert all(math.isfinite(live[k]) for k in ['loss','gradient','seconds'])
                ids=[i for r in range(16) for i in read(folder/f'rank{r:02d}_EXPOSURE.json')['indices']]
                assert len(ids)==len(set(ids))==32;checks.append(dict(epoch=epoch,LIVE=live,unique_first_batch=32))
        assert checks;result['checks']=checks
    else:
        root=wf/'predictions'/cfg['name']/'formal'
        if a.mode=='PRED_COMPLETE':
            done=read(root/'COMPLETE.json');assert done['scenes']==115434 and not done['engineering_only'] and not done['uses_actual_nine_trajectories_as_input']
            assert ref(done['result']['path'])==done['result']
            with np.load(done['result']['path']) as z:
                assert np.array_equal(z['indices'],np.arange(115434)) and z['trajectories'].shape==(115434,candidates,8,3) and np.isfinite(z['trajectories']).all()
            result.update(scenes=115434,source_prediction=ref(root/'COMPLETE.json'))
        else:
            checks=[]
            for rank in range(16):
                folder=root/f'rank{rank:02d}'
                if (folder/'COMPLETE.json').exists():
                    done=read(folder/'COMPLETE.json');assert done['actual_G_not_run'] and done['auxiliary_calls']==calls
                    checks.append(dict(rank=rank,committed=done['scenes']))
                else:
                    live=read(folder/'LIVE.json');assert 0<live['done']<=live['total'];checks.append(dict(rank=rank,LIVE=live))
            result['rank_checks']=checks
    atomic(destination,result,True);print('IL_SUPPLEMENT_REVIEW_PASS',cfg['name'],a.mode,flush=True)


def feedback(a):
    import numpy as np
    from b13_il_fullspace_control import BASE,FEEDBACK_BASE,Bank,CONTROL_LIBRARY
    manifest=read(FEEDBACK_BASE/'CASES.json');root=FEEDBACK_BASE/'K10/formal';rows=[]
    expected=Bank(10,-1).shifts(np.zeros(384),1.)[read(CONTROL_LIBRARY)['slots']]*np.float32(1.5)
    for rank in range(a.pool*64,a.pool*64+64):
        path=root/f'workers/rank{rank:03d}/LIVE.json';done=root/f'workers/rank{rank:03d}/COMPLETE.json'
        if path.exists():live=read(path);assert live['done']>0 and live['actual_G'] and live['single_dose'];rows.append(dict(rank=rank,LIVE=live))
        elif done.exists():rows.append(dict(rank=rank,COMPLETE=read(done)))
    assert len(rows)==64
    examples=[]
    for rank in range(a.pool*64,a.pool*64+min(8,64)):
        index=rank;case=manifest['cases'][index];path=root/'cases'/case['token']/'COMPLETE.json'
        receipt=read(path);assert receipt['K']==10 and receipt['doses']==[1.5] and receipt['library']==ref(CONTROL_LIBRARY)
        with np.load(receipt['arrays']['path']) as z:
            assert z['trajectories'].shape==(1,11,5,8,3) and z['terms'].shape==(1,11,5,3)
            assert np.isfinite(z['states']).all() and z['states'].dtype==np.float64 and np.isfinite(z['terms']).all()
            assert np.array_equal(z['delta'][0],expected)
            assert np.max(abs(z['conditional_own'][0,0]-case['base_own']))<1e-8
        examples.append(dict(index=index,token=case['token'],source=ref(path)))
    destination=BASE/'engineering/feedback'/('pool'+str(a.pool)+'_INITIAL.json')
    atomic(destination,dict(status='PASS_B13_IL_FULL384_FEEDBACK_INITIAL',time=stamp(),pool=a.pool,
        workers=rows,examples=examples,ordinary_ePDMS_not_inferred_from_conditional_scores=True),True)
    print('IL_FULL384_FEEDBACK_INITIAL_PASS',a.pool,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config');p.add_argument('--mode',choices=['A_INITIAL','A_COMPLETE','PRED_INITIAL','PRED_COMPLETE'])
    p.add_argument('--feedback-pool',type=int);a=p.parse_args()
    if a.feedback_pool is not None:a.pool=a.feedback_pool;feedback(a)
    else:assert a.config and a.mode;review(a)
