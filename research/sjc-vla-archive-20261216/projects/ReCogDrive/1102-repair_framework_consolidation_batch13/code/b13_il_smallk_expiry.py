"""Observe the six expiring jobs and preserve a task-local recovery inventory.

No queue, claim, resident, cloud job or scientific result is modified. Completed
artifacts are distinguished from live progress and uncommitted partial files.
"""
from b13_common import *
import argparse, concurrent.futures

SMALL=ROOT/'stage4_il_v1_clean'
EXT=SMALL/'extension_K9_K10_v1'
DEST=EXT/'resource_expiry_handoff_v1'
WF=EXT/'workflow'
SUBMISSIONS=['r119_IL_v1_K9K10_feedback_resume.json','r120_IL_v1_K9K10_workflow.json','r121_IL_v1_K9K10_report.json']


def cloud():
    sys.path.insert(0,str(W/'1016-rl_representation_analysis/code'))
    from cloud_api import request
    pods=read(W/'1102-single_front_repair_advancement_batch12/resources/POOL_EFFECTIVE.json')['allowed_pods']
    def one(pod):
        ident=pod.removesuffix('-master-0')
        d=request('pai-dlc','2020-12-03','GetJob','GET','/api/v1/jobs/'+ident)
        return dict(pod=pod,**{k:d.get(k) for k in ['JobId','DisplayName','Status','ReasonCode','ReasonMessage','GmtRunningTime','GmtEndTime']})
    with concurrent.futures.ThreadPoolExecutor(6) as pool:return list(pool.map(one,pods))


def quick(nodes):
    libraries=[];models=[];tasks=[]
    for K in [9,10]:
        for label in ['L1','L15','L2']:
            folder=SMALL/f'library_batched_v1/K{K}/{label}'
            proof=folder/'merged/COMPLETE.json'
            libraries.append(dict(K=K,label=label,completed_pool_ids=sorted(int(p.parent.name) for p in (folder/'full/pools').glob('*/COMPLETE.json')),
                merged=ref(proof) if proof.exists() else None))
    for path in sorted((EXT/'configs').glob('*.json')):
        cfg=read(path);run=WF/'runs'/cfg['name']/'formal';pred=WF/'predictions'/cfg['name']/'formal';score=WF/'scorers'/cfg['name']/'formal'
        epochs=[];live=[]
        for n in range(1,5):
            folder=run/f'epoch{n}'
            if (folder/'COMPLETE.json').exists():epochs.append(n)
            elif (folder/'LIVE.json').exists():live.append(read(folder/'LIVE.json'))
        models.append(dict(name=cfg['name'],config=ref(path),completed_A_epochs=epochs,
            A_complete=(run/'COMPLETE.json').exists(),last_uncheckpointed_A_progress=live[-1] if live else None,
            prediction_complete=(pred/'COMPLETE.json').exists(),completed_prediction_ranks=sorted(int(p.parent.name[4:]) for p in pred.glob('rank*/COMPLETE.json')),
            scorer_complete=(score/'COMPLETE.json').exists()))
    for name in SUBMISSIONS:
        for ident in read(ROOT/'resources/submissions'/name)['tasks']:
            result=POOL/'results'/f'{ident}.json';started=POOL/'claims'/ident/'STARTED.json'
            state='UNCLAIMED';owner=POOL/'claims'/ident/'OWNER.json'
            if owner.exists():state='CLAIMED_NOT_STARTED'
            if started.exists():state='STARTED_WITHOUT_RESULT'
            if result.exists():state=read(result)['status']
            tasks.append(dict(task=ident,state=state,task_spec=ref(POOL/'tasks'/f'{ident}.json'),
                started=read(started) if started.exists() else None,result=ref(result) if result.exists() else None))
    return dict(status='OBSERVING_RESOURCE_EXPIRY_NOT_SCIENCE_ACCEPTANCE',time=stamp(),nodes=nodes,libraries=libraries,models=models,tasks=tasks,
        original_results_untouched=True,live_steps_are_not_checkpoints=True)


def signature(snapshot):
    return hashlib.sha256(json.dumps(dict(libraries=snapshot['libraries'],models=snapshot['models'],
        tasks=[(row['task'],row['state']) for row in snapshot['tasks']]),sort_keys=True).encode()).hexdigest()


def audit(snapshot):
    import numpy as np
    assert all(row['Status'] in ['Stopped','Succeeded','Failed'] for row in snapshot['nodes'])
    checkpoints=[];predictions=[];libraries=[];partial_training=[]
    for model in snapshot['models']:
        cfg=read(model['config']['path']);name=cfg['name'];run=WF/'runs'/name/'formal';pred=WF/'predictions'/name/'formal'
        for n in model['completed_A_epochs']:
            folder=run/f'epoch{n}';receipt=read(folder/'COMPLETE.json');weights=receipt['weights']
            assert sha(weights['path'])==weights['sha256']
            ranks=[read(folder/f'rank{r:02d}_FINAL.json') for r in range(16)]
            assert len({r['weights_sha256'] for r in ranks})==1
            assert receipt['exposed']==32768 and receipt['calls']==3 and not receipt['engineering_only']
            checkpoints.append(dict(name=name,epoch=n,weights=weights,receipt=ref(folder/'COMPLETE.json'),all16_rank_weights_equal=True))
        if model['last_uncheckpointed_A_progress']:
            partial_training.append(dict(name=name,completed_epochs=model['completed_A_epochs'],
                not_recoverable_as_weights=model['last_uncheckpointed_A_progress'],
                restart_from_epoch=max(model['completed_A_epochs'],default=0)+1,
                partial_epoch_directory_must_be_archived_before_exact_original_train_resume=True))
        for r in model['completed_prediction_ranks']:
            proof=read(pred/f'rank{r:02d}/COMPLETE.json');assert sha(proof['result']['path'])==proof['result']['sha256']
        if model['prediction_complete']:
            proof=read(pred/'COMPLETE.json');assert proof['scenes']==115434
            assert sha(proof['result']['path'])==proof['result']['sha256']
            with np.load(proof['result']['path']) as z:
                assert np.array_equal(z['indices'],np.arange(115434))
                assert z['trajectories'].shape==(115434,cfg['K']+1,8,3) and np.isfinite(z['trajectories']).all()
            predictions.append(dict(name=name,scenes=proof['scenes'],source=ref(pred/'COMPLETE.json'),result=proof['result'],full_sha_verified=True))
    for library in snapshot['libraries']:
        K=library['K'];label=library['label'];folder=SMALL/f'library_batched_v1/K{K}/{label}'
        if library['merged']:
            d=read(library['merged']['path']);assert d['scenes']==115434
            arrays={}
            for key,shape in [('delta_path',(115434,K+1,384)),('trajectory_path',(115434,K+1,5,8,3)),('components_path',(115434,K+1,5,7))]:
                a=np.load(d[key],mmap_mode='r');assert a.shape==shape
                arrays[key]=dict(path=d[key],bytes=Path(d[key]).stat().st_size,shape=list(a.shape),validation='header and dimensions; scientific generation receipt retained')
            teacher=d['teacher_final'];assert sha(teacher['path'])==teacher['sha256']
            libraries.append(dict(K=K,label=label,complete=True,scenes=115434,receipt=library['merged'],arrays=arrays,teacher=teacher))
            continue
        saved=0;completed_ranks=[];partial_ranks=[];orphans=[]
        for rank in range(1024):
            root=folder/f'full/workers/{rank:03d}';proof=root/'COMPLETE.json'
            if proof.exists():
                d=read(proof);expected=len(range(rank,115434,1024));assert d['scenes']==expected
                saved+=expected;completed_ranks.append(rank)
                continue
            receipts=sorted((root/'chunks').glob('*/COMPLETE.json'));n=0
            for i,p in enumerate(receipts):
                assert int(p.parent.name)==i,'Noncontiguous committed chunk prefix'
                d=read(p);assert Path(d['result']['path']).is_file();n+=d['scenes']
            if n:partial_ranks.append(dict(rank=rank,committed_scenes=n,complete_chunks=len(receipts)));saved+=n
            for chunk in (root/'chunks').glob('*'):
                if chunk.is_dir() and not (chunk/'COMPLETE.json').exists():
                    orphan=[str(p) for p in chunk.iterdir() if p.is_file()]
                    if orphan:orphans.append(dict(rank=rank,chunk=str(chunk),uncommitted_files=orphan))
        libraries.append(dict(K=K,label=label,complete=False,committed_scenes=saved,total_scenes=115434,
            completed_ranks=completed_ranks,partial_ranks=partial_ranks,uncommitted_chunks_preserved=orphans,
            completed_pool_ids=library['completed_pool_ids'],validation='completed worker/chunk receipts and referenced file presence; no full-array scientific acceptance'))
    result=dict(status='PASS_B13_IL_SMALLK_EXPIRED_RESOURCES_PROGRESS_PRESERVED',time=stamp(),
        cloud=ref(DEST/'CLOUD_LATEST.json'),snapshot=ref(DEST/'CURRENT.json'),completed_A_checkpoints=checkpoints,
        full_prediction_artifacts=predictions,libraries=libraries,partial_A_not_checkpointed=partial_training,
        tasks_interrupted_by_expiry=[r for r in snapshot['tasks'] if r['state']=='STARTED_WITHOUT_RESULT'],
        pending_tasks=[r for r in snapshot['tasks'] if r['state'] in ['UNCLAIMED','CLAIMED_NOT_STARTED']],
        queue_claims_unchanged=True,original_outputs_not_moved_or_deleted=True,
        requires_replacement_nodes=True,scientific_extension_still_incomplete=True)
    atomic(DEST/'PRESERVATION_ACCEPTANCE.json',result,True)
    print('PROGRESS_PRESERVED',len(checkpoints),'A checkpoints',len(predictions),'full predictions',flush=True)


def watch():
    DEST.mkdir(parents=True,exist_ok=True);previous=None;quiet=0;last_cloud=None
    while True:
        nodes=cloud();snapshot=quick(nodes);sig=signature(snapshot)
        cloud_summary=[(r['JobId'],r['Status']) for r in nodes]
        atomic(DEST/'CLOUD_LATEST.json',dict(time=stamp(),nodes=nodes))
        atomic(DEST/'CURRENT.json',snapshot)
        if cloud_summary!=last_cloud or sig!=previous:
            print('EXPIRY_PROGRESS',stamp(),json.dumps(dict(nodes=cloud_summary,
                libraries=[(r['K'],r['label'],len(r['completed_pool_ids']),bool(r['merged'])) for r in snapshot['libraries']],
                models=[(r['name'],r['completed_A_epochs'],r['prediction_complete'],r['scorer_complete']) for r in snapshot['models']]),ensure_ascii=False),flush=True)
        ended=all(r['Status'] in ['Stopped','Succeeded','Failed'] for r in nodes)
        quiet=quiet+1 if ended and sig==previous else 0
        if quiet>=2:
            audit(snapshot)
            print('ALL_SIX_STOPPED_AND_TWO_QUIET_PASSES',flush=True)
            return
        previous=sig;last_cloud=cloud_summary;time.sleep(30)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['watch']);p.parse_args();watch()
