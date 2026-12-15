"""Complete ordinary evaluation without F/H adaptation; immutable native cores."""
from b13_common import *
import argparse, math

BASE=ROOT/'supplement_20261106_e2e/native_scorer_transfer'
FAMILIES=['IL','RL']


def prepare():
    check_code()
    common_meta=read(NV/'resources/DATA.json')
    il=next(g for g in read(RUN/'workflow/FINAL_ACCEPTANCE.json')['groups'] if g['K']==10 and g['dose']==1.5)['models']
    rl=[m for m in read(ROOT/'stage2_strength/MAIN_METHOD_SELECTION.json')['models'] if m['dose']=='L15']
    for family,models in [('IL',il),('RL',rl)]:
        items=[]
        for m in models:
            source=m['config'];assert ref(source['path'])==source
            cfg=read(source['path']);wf=Path(cfg.get('workflow_root',ROOT/'stage1_workflow'))
            if family=='RL':
                own_meta=read(cfg.get('data_manifest',str(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/DATA.json')))
                assert all(own_meta['indices'][pop]==common_meta['indices'][pop] for pop in ['TRAIN','TUNE','TEST'])
            initial=wf/'scorers'/cfg['name']/'formal/epoch0'
            zero=read(initial/'evaluation/TUNE/COMPLETE.json')
            pred=wf/'predictions'/cfg['name']/'formal/COMPLETE.json'
            assert read(pred)['scenes']==115434 and zero['scenes']==17475
            items.append(dict(seed=cfg['seed'],config=source,workflow=str(wf),name=cfg['name'],
                original_weights=ref(initial/'weights.pt'),source_prediction=ref(pred),
                TUNE_reference=ref(initial/'evaluation/TUNE/COMPLETE.json')))
        assert len(items)==3
        atomic(BASE/family/'CONFIG.json',dict(status='FROZEN_NATIVE_SCORER_ONLY_ABLATION',time=stamp(),family=family,
            models=items,no_new_A_training_required='Identical upstream A3/library; its accepted predictions reused exactly.',
            removed='Only candidate-feedback adaptation of attention and six heads',
            original_native_initialization=True,single_front=True,choice_fixed_S0_S4=True),True)
    print('NATIVE_SCORER_CONTROL_PREPARED',flush=True)


def gpu_worker(a):
    family=a.family;engineering=not a.scope.startswith('formal')
    environment('native_scorer_control/'+family+'/'+a.scope+'/r'+str(a.rank),'drivor');check_code()
    import torch,numpy as np
    from b8s2_model_v1 import native_parts,KEYS,proxy as v1_proxy
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    folder=BASE/family/a.scope/f'rank{a.rank:02d}'
    if (folder/'COMPLETE.json').exists():return
    contract=read(BASE/family/'CONFIG.json');parts,_=native_parts();parts.cuda().eval().requires_grad_(False)
    s8=W/'1028-drivor_trajectory_selection_batch8/stage2'
    scene=torch.tensor(np.array(np.load(s8/'cache/native_scene_v1/scene.npy',mmap_mode='r')[:,:16]),device='cuda')
    ego=torch.tensor(np.array(np.load(s8/'cache/native_scene_v1/ego.npy',mmap_mode='r')),device='cuda')
    meta=read(NV/'resources/DATA.json');records=[]
    def proxy(logits):
        if family=='RL':return v1_proxy(logits)
        nc,dac,ttc,ep,ddc,hc=torch.nn.functional.logsigmoid(logits).unbind(-1)
        weighted=torch.logsumexp(torch.stack([ttc+math.log(14.),ep+math.log(15.),hc+math.log(2.)],-1),-1)-math.log(31.)
        return 10.*nc+13.*dac+6.*ddc+weighted
    for m in contract['models']:
        saved=torch.load(m['original_weights']['path'],map_location='cpu',weights_only=False)
        for key in ['attention','heads']:
            original=parts[key].state_dict();assert set(original)==set(saved[key])
            assert all(torch.equal(original[k].cpu(),v) for k,v in saved[key].items()),'epoch0 must be native initialization'
        pred=read(m['source_prediction']['path']);assert ref(m['source_prediction']['path'])==m['source_prediction']
        with np.load(pred['result']['path']) as cache:
            assert np.array_equal(cache['indices'],np.arange(115434))
            with torch.inference_mode():
                plan=torch.tensor(cache['trajectories'],device='cuda')
                query=torch.cat([parts['position'](plan[i:i+256].flatten(2)) for i in range(0,115434,256)])
                del plan
        for pop in (['TUNE'] if engineering else ['TRAIN','TUNE','TEST']):
            population=np.array(meta['indices'][pop]);out_ids=[];out_scores=[]
            batches=list(range(0,len(population),128))
            if engineering:batches=batches[:a.world]
            assigned=batches[a.rank::a.world]
            with torch.inference_mode():
                for number,start in enumerate(assigned):
                    ii=population[start:start+128];ti=torch.tensor(ii,device='cuda')
                    tokens=parts['attention'](query[ti],scene[ti])+ego[ti]
                    logits=torch.stack([parts['heads'][key](tokens).squeeze(-1) for key in KEYS],-1)
                    scores=proxy(logits).cpu().numpy();assert np.isfinite(scores).all()
                    out_ids.extend(ii.tolist());out_scores.append(scores)
                    if number%20==0:atomic(folder/'LIVE.json',dict(time=stamp(),seed=m['seed'],population=pop,done=number+1,total=len(assigned)))
            arrays=npz(folder/(m['name']+'_'+pop+'.npz'),indices=np.array(out_ids,np.int64),scores=np.concatenate(out_scores))
            records.append(dict(seed=m['seed'],population=pop,scenes=len(out_ids),arrays=arrays))
        del query
    atomic(folder/'COMPLETE.json',dict(status='COMPLETE_NATIVE_SCORER_TRANSFER_RANK',time=stamp(),rank=a.rank,world=a.world,
        family=family,records=records,engineering_only=engineering,all_native_weights_unchanged=True,
        input_is_A3_prediction_not_actual_G=True,config=ref(BASE/family/'CONFIG.json')),True)


def pool(a):
    check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    folder=BASE/a.family/a.scope;folder.mkdir(parents=True,exist_ok=True);children=[]
    for rank,device in enumerate(devices):
        log=(folder/f'worker{rank:02d}.log').open('x')
        child=subprocess.Popen([sys.executable,'-u','-B',__file__,'worker','--family',a.family,'--scope',a.scope,
            '--rank',str(rank),'--world','16'],stdout=log,stderr=subprocess.STDOUT,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=device))
        children.append((child,log))
    failures=[]
    for child,log in children:
        rc=child.wait();log.close()
        if rc:failures.append(rc)
    assert not failures,failures
    atomic(folder/'COMPLETE.json',dict(status='COMPLETE_NATIVE_SCORER_TRANSFER_POOL',time=stamp(),world=16,
        family=a.family,engineering_only=not a.scope.startswith('formal')),True)


def merge(a):
    check_code();import numpy as np
    from b13_v2_policy_math import compose
    folder=BASE/a.family/a.scope;world=1 if a.scope=='DSW' else 16;formal=a.scope.startswith('formal')
    contract=read(BASE/a.family/'CONFIG.json');meta=read(NV/'resources/DATA.json');results=[];parities=[]
    rank_records=[read(folder/f'rank{rank:02d}/COMPLETE.json') for rank in range(world)]
    assert all(r['world']==world and r['rank']==rank for rank,r in enumerate(rank_records))
    for m in contract['models']:
        cfg=read(m['config']['path']);proof=read(cfg['feedback']) if a.family=='IL' else None
        raw=np.load(cfg['components_path'],mmap_mode='r') if a.family=='RL' else None
        for pop in (['TRAIN','TUNE','TEST'] if formal else ['TUNE']):
            chunks=[];indices=[]
            for rank in rank_records:
                row=next(r for r in rank['records'] if r['seed']==m['seed'] and r['population']==pop)
                assert ref(row['arrays']['path'])==row['arrays']
                with np.load(row['arrays']['path']) as z:indices.extend(z['indices'].tolist());chunks.append(z['scores'])
            indices=np.array(indices,np.int64);scores=np.concatenate(chunks);order=np.argsort(indices)
            indices=indices[order];scores=scores[order];assert len(indices)==len(np.unique(indices));choice=scores.argmax(1)
            if pop=='TUNE':
                reference=read(m['TUNE_reference']['path'])
                with np.load(reference['result']['path']) as old:
                    lookup={int(i):j for j,i in enumerate(old['indices'])};rows=np.array([lookup[int(i)] for i in indices])
                    error=float(abs(scores-old['scores'][rows]).max());changed=int((choice!=old['choice'][rows]).sum())
                assert error<1e-4 and changed==0,(a.family,m['seed'],error,changed)
                parities.append(dict(seed=m['seed'],scenes=len(indices),maximum_score_difference=error,choice_changes=changed))
            if not formal:continue
            expected=np.array(meta['indices'][pop]);assert np.array_equal(indices,np.sort(expected))
            if a.family=='RL':
                selected=np.array(raw[indices,choice,:,0])*100.;base=np.array(raw[indices,0,:,0])*100.
            else:
                paths=proof['arrays'];terms=np.load(paths['terms'],mmap_mode='r');edges=np.load(paths['edge'],mmap_mode='r');previous=np.load(proof['previous'])
                lookup={int(i):j for j,i in enumerate(indices)};prev=np.array([lookup.get(int(previous[i]),-1) for i in indices])
                own=np.array(terms[indices]);edge=np.array(edges[indices]);selected=compose(own,edge,prev,choice)
                base=compose(own,edge,prev,np.zeros(len(indices),np.int64))
            out=npz(BASE/a.family/'evaluation'/m['name']/pop/'RESULTS.npz',indices=indices,scores=scores,choice=choice,
                selected_per_noise=selected,Base_per_noise=base)
            results.append(dict(seed=m['seed'],population=pop,scenes=len(indices),score=float(selected.mean()),Base=float(base.mean()),
                delta=float((selected-base).mean()),result=out,ordinary=True,full_policy_EC=a.family=='IL',fixed_choice_S0_S4=True))
    logical_scope='formal' if formal else 'DSW' if a.scope=='DSW' else 'real16'
    status='PASS_NATIVE_SCORER_TRANSFER_FULL_ORDINARY' if formal else 'PASS_NATIVE_SCORER_TRANSFER_'+logical_scope
    atomic(BASE/a.family/(logical_scope+'_GATE.json'),dict(status=status,time=stamp(),family=a.family,actual_scope=a.scope,TUNE_native_parity=parities,results=results,
        no_ranking_or_threshold_or_TEST_calibration=True,exact_unchanged_A3_predictions=True,config=ref(BASE/a.family/'CONFIG.json')),True)
    print('NATIVE_SCORER_CONTROL_ACCEPTED',a.family,a.scope,flush=True)


def smoke(a):
    assert __import__('socket').gethostname().startswith('dsw-')
    import torch
    assert torch.cuda.device_count()==1
    a.scope='DSW';a.rank=0;a.world=1;gpu_worker(a);merge(a)


def dispatch(a):
    check_code();code=Path(__file__).resolve();tasks=[]
    for family in FAMILIES:
        stem='b13_native_score_'+family.lower()
        tasks.append(submit(stem+'_real16',code,['pool','--family',family,'--scope','real16'],gpu=16,cpu=64,
            needs=[need(BASE/family/'DSW_GATE.json','PASS_NATIVE_SCORER_TRANSFER_DSW')],priority=410))
        tasks.append(submit(stem+'_gate',code,['merge','--family',family,'--scope','real16'],cpu=16,
            needs=[need(BASE/family/'real16/COMPLETE.json','COMPLETE_NATIVE_SCORER_TRANSFER_POOL')],priority=400))
        tasks.append(submit(stem+'_formal',code,['pool','--family',family],gpu=16,cpu=64,
            needs=[need(BASE/family/'real16_GATE.json','PASS_NATIVE_SCORER_TRANSFER_real16')],priority=420))
        tasks.append(submit(stem+'_accept',code,['merge','--family',family],cpu=32,
            needs=[need(BASE/family/'formal/COMPLETE.json','COMPLETE_NATIVE_SCORER_TRANSFER_POOL')],priority=400))
    atomic(ROOT/'resources/submissions/native_scorer_transfer_v1.json',dict(time=stamp(),tasks=tasks,
        original_native_cores_only=True,all_original_and_K1_work_higher_priority=True),True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','pool','merge','smoke','dispatch'])
    p.add_argument('--family',choices=FAMILIES);p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=16)
    a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='worker':gpu_worker(a)
    else:globals()[a.action](a)
