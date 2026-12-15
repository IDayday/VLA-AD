"""Dependency-driven low-priority complete workflow after qualified enterprise pairs."""
from s215_common_v1 import *
import copy,fcntl,subprocess
PAIR=ROOT/'S216_targeted_build/pairing_v1'
GROUP='b16_s216_enterprise_build_v1'

def submit(ident,gpu,cpu,mem,args,deps,codes=(),required=()):
    command=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group',GROUP,
        '--gpus',str(gpu),'--cpus',str(cpu),'--mem-gb',str(mem),'--priority',
        str(read(ROOT/'resources/SYN_LOWEST_PRIORITY_V1.json')['priority']),'--stall-seconds','2400']
    for dep in deps:command+=['--after',dep]
    for code in codes:command+=['--code',str(code)]
    for path,status in required:command+=['--require-status',str(path)+'='+status]
    d=json.loads(subprocess.check_output(command+['--','{python}','-u','-B']+list(map(str,args)),text=True))
    save(ROOT/'resources/tasks'/f'{ident}.json',d);return ident

def main():
    while not (PAIR/'FULL_ACCEPTANCE_V1.json').exists():
        if (PAIR/'NO_ELIGIBLE_FAILURES_V1.json').exists():return
        time.sleep(60)
    build=submit('b16_s216_weighted_library_build_v1',0,12,64,[ROOT/'code/s216_library_build_v1.py','build'],
        ['b16_s216_pairs_full_accept_v1'],[ROOT/'code/s216_library_math_v1.py'])
    fit=ROOT/'S216_targeted_build/library_fit_v1'
    while not (fit/'COMPLETE.json').exists():
        if (fit/'NO_NEW_QUALIFIED_PAIR_V1.json').exists():
            print('S216_NO_QUALIFIED_PAIR_NO_IDENTICAL_RETRAINING',flush=True);return
        time.sleep(60)
    path=read(fit/'COMPLETE.json')['library']['path'];lib=read(path);folder=B16/'feedback/NEW'/lib['variant']
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',B16_LIBRARY_PATH=path,PYTHONDONTWRITEBYTECODE='1',
            PYTHONPATH=os.pathsep.join([str(B16/'frozen/feedback_v1'),str(B16/'frozen/train_v1')]))
        log=fit/'DSW_ALL33_CURRENT_REAL_G_FEEDBACK_V1.log'
        with log.open('x') as handle:
            subprocess.run([sys.executable,'-u','-B',str(B16/'frozen/feedback_v1/b16_feedback_worker.py'),
                '--scope','DSW','--rank','0','--world','1'],env=env,stdout=handle,stderr=subprocess.STDOUT,check=True)
        assert read(folder/'K32/DSW_GATE.json')['five_noises']
    baseline=read(B16/'resources/NEW_BASELINE.json');cfg=copy.deepcopy(read(baseline['config']['path']))
    cfg.update(name='B16_S216_REAL_PLUS_ENTERPRISE_S20261027',K=32,workflow_root=str(B16/'workflow/NEW'),
        feedback=str(folder/'K32/merged/v1/L0/COMPLETE.json'),behavior_teacher=str(folder/'teacher/COMPLETE.json'),
        delta_path=str(folder/'teacher/delta.npy'),source_baseline=ref(B16/'resources/NEW_BASELINE.json'),
        ablation_library=ref(path),no_synthetic=False,synthetic_use='library construction only',
        real_only_A3_and_F_training=True,initialization='same declared released IL G and native DrivoR F; no historical learned weights')
    cfg.pop('engineering_recovery',None)
    cp=B16/'configs/NEW/S216_REAL_PLUS_ENTERPRISE.json';cp.parent.mkdir(parents=True,exist_ok=True)
    with cp.open('x') as handle:json.dump(cfg,handle,indent=2)
    feedback_codes=[B16/'frozen/feedback_v1'/x for x in ['b16_feedback_worker.py','b16_feedback_merge.py','b16_cross_kv.py']]
    feedback_codes+=[B16/'resources/TRAIN_BUILD.json']
    train_codes=[B16/'resources/TRAIN_BUILD.json',B16/'code/score_ddp.py']
    pre='b16_s216_bank';tasks=[build]
    gate=submit(pre+'_real16_v1',16,160,512,[B16/'code/feedback_job.py','pool','--library',path,'--scope','real16'],
        [build],feedback_codes,[(folder/'K32/DSW_GATE.json','PASS_B13_IL_FULL_FEEDBACK_DSW')])
    accept=submit(pre+'_real16_accept_v1',0,12,64,[ROOT/'code/s213_real16_accept_v1.py','--library',path],[gate])
    tasks += [gate,accept];feedback=[]
    for shard in range(16):
        feedback.append(submit(pre+f'_feedback_p{shard:02d}_v1',16,160,512,
            [B16/'code/feedback_job.py','pool','--library',path,'--pool',shard,'--world','1024'],[accept],feedback_codes))
    tasks += feedback
    teacher=submit(pre+'_teacher_v1',0,12,64,[B16/'code/prepare_teacher.py','--library',path],feedback)
    official=submit(pre+'_official_policy_gate_v1',0,12,64,[B16/'code/check_actual_policy_gate.py','--library',path],feedback,feedback_codes)
    merge=submit(pre+'_merge_v1',0,32,128,[B16/'code/feedback_job.py','merge','--library',path],[official],feedback_codes)
    accepted=submit(pre+'_source_accept_v1',0,12,64,[B16/'code/accept_library.py','--library',path],[teacher,merge],feedback_codes)
    train=submit(pre+'_train_v1',16,96,384,[B16/'code/train_job.py','train','--config',cp],[teacher],train_codes)
    predict=submit(pre+'_predict_v1',16,96,384,[B16/'code/train_job.py','predict','--config',cp],[train],train_codes)
    score=submit(pre+'_scorer_v1',16,96,384,[B16/'code/score_launch_v2.py','--config',cp],[predict,accepted],train_codes)
    final=submit(pre+'_independent_accept_v1',0,12,64,[ROOT/'code/s216_workflow_accept_v1.py','--config',cp],[score],
        [B16/'code/accept_one_ablation.py'])
    tasks += [teacher,official,merge,accepted,train,predict,score,final]
    save(ROOT/'resources/S216_FULL_WORKFLOW_TASK_GRAPH_V1.json',dict(status='SUBMITTED_MATCHED_REAL_PLUS_ENTERPRISE_LIBRARY_WORKFLOW',
        tasks=tasks,library=ref(path),config=ref(cp),no_historical_A_or_F_weights=True,
        no_heldout_scores_in_construction=True,no_static_node_assignment=True,
        matched_real_training_exposure=True,priority=read(ROOT/'resources/SYN_LOWEST_PRIORITY_V1.json')['priority']))
    print('S216_COMPLETE_FRESH_A3_F_WORKFLOW_SUBMITTED',len(tasks),flush=True)
    subprocess.run(['/mnt/workspace/compute-pool/bin/pool','watch','--group',GROUP],check=True)

if __name__=='__main__':main()
