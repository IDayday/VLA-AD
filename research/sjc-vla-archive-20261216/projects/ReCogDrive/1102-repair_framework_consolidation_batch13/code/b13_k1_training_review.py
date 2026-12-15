"""DSW CPU review of actual K1 training checkpoints and full predictions."""
from b13_common import *
from b13_k1_workflow import BASE,WF,FAMILIES,DOSES,SEEDS,config
import argparse,math


def review(a):
    import numpy as np
    cp=config(a.family,a.dose,a.seed);cfg=read(cp)
    assert cfg['K']==1 and cfg['base_family']=='FRONT_CONTROL' and cfg['course']=='DIRECT3'
    assert cfg['teacher_count']==32768 and cfg['no_CEM'] and cfg['no_synthetic']
    mode=a.mode;dest=BASE/'engineering/workflows'/cfg['name']/(mode+'.json')
    if dest.exists():
        old=read(dest);assert old['config']==ref(cp)
        print('K1_WORKFLOW_REVIEW_ALREADY_SAVED',cfg['name'],mode,flush=True);return
    result=dict(status='PASS_B13_K1_WORKFLOW_'+mode,time=stamp(),config=ref(cp),reviewer=ref(Path(__file__).resolve()))
    if mode.startswith('A_'):
        root=WF/'runs'/cfg['name']/'formal';checks=[]
        for epoch in range(1,5):
            folder=root/f'epoch{epoch}'
            if mode=='A_COMPLETE':
                done=read(folder/'COMPLETE.json');ranks=[read(folder/f'rank{r:02d}_FINAL.json') for r in range(16)]
                assert not done['engineering_only'] and done['exposed']==32768 and done['calls']==3
                assert len({r['weights_sha256'] for r in ranks})==1 and any(t['gradient']>0 for t in done['trace'])
                assert sha(done['weights']['path'])==done['weights']['sha256']
                checks.append(dict(epoch=epoch,source=ref(folder/'COMPLETE.json'),exposed=32768,rank_weights_equal=True))
            elif (folder/'LIVE.json').exists():
                live=read(folder/'LIVE.json')
                assert 0<live['step']<=live['total'] and live['calls']==3 and live['gradient']>0
                assert all(math.isfinite(live[k]) for k in ['loss','gradient','seconds'])
                exposure=[read(folder/f'rank{r:02d}_EXPOSURE.json') for r in range(16)]
                ids=[i for r in exposure for i in r['indices']];assert len(ids)==32 and len(set(ids))==32
                checks.append(dict(epoch=epoch,LIVE=live,unique_global_first_batch=32))
        assert checks
        if mode=='A_COMPLETE':assert not read(root/'COMPLETE.json')['engineering_only']
        result['checks']=checks
    else:
        root=WF/'predictions'/cfg['name']/'formal';completed=0;checks=[];models=set()
        if mode=='PRED_COMPLETE':
            done=read(root/'COMPLETE.json')
            assert done['scenes']==115434 and not done['engineering_only'] and not done['uses_actual_nine_trajectories_as_input']
            assert sha(done['result']['path'])==done['result']['sha256']
            with np.load(done['result']['path']) as z:
                assert np.array_equal(z['indices'],np.arange(115434)) and z['trajectories'].shape==(115434,2,8,3)
                assert np.isfinite(z['trajectories']).all()
            result.update(scenes=115434,source=ref(root/'COMPLETE.json'),two_candidates_only=True)
        else:
            for rank in range(16):
                folder=root/f'rank{rank:02d}';path=folder/'COMPLETE.json'
                if path.exists():
                    done=read(path);assert not done['engineering_only'] and done['auxiliary_calls']==3 and done['actual_G_not_run']
                    models.add(done['model']['sha256'])
                    with np.load(done['result']['path']) as z:
                        ids=z['indices'];assert np.array_equal(ids,np.arange(115434)[rank::16])
                        assert z['trajectories'].shape==(len(ids),2,8,3) and np.isfinite(z['trajectories']).all()
                    completed+=done['scenes'];checks.append(dict(rank=rank,committed=done['scenes']))
                else:
                    live=read(folder/'LIVE.json');assert 0<live['done']<=live['total'];checks.append(dict(rank=rank,LIVE=live))
            assert len(models)<=1
            result.update(committed_scenes=completed,rank_checks=checks)
    atomic(dest,result,True);print('K1_WORKFLOW_REVIEW_PASS',cfg['name'],mode,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--family',choices=FAMILIES,required=True);p.add_argument('--dose',choices=DOSES,type=float,required=True)
    p.add_argument('--seed',choices=SEEDS,type=int,default=20261026);p.add_argument('--mode',choices=['A_INITIAL','A_COMPLETE','PRED_INITIAL','PRED_COMPLETE'],required=True)
    review(p.parse_args())
