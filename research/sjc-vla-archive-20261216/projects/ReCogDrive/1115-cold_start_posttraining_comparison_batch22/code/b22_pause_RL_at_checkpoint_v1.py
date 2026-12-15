"""CPU-only task-local control: validate owner, save next checkpoint, stop ONLY its PGID."""
from b22_common_v1 import *
import argparse,signal,shutil
POOL=Path('/mnt/workspace/compute-pool/pools/main')

def identity(pid):
    p=Path('/proc')/str(pid);stat=(p/'stat').read_text();fields=stat[stat.rfind(')')+2:].split()
    return dict(pid=pid,start_ticks=fields[19],pgid=int(fields[2]),
        boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),pid_namespace=os.readlink(p/'ns/pid'),
        command=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace'))

def group_members(pgid):
    rows=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            st=(p/'stat').read_text();v=st[st.rfind(')')+2:].split()
            if int(v[2])==pgid and v[0]!='Z':rows.append(int(p.name))
        except (FileNotFoundError,ProcessLookupError):pass
    return rows

def main(a):
    request=read(a.request);node=os.uname().nodename
    target=next((v for v in request['routes'] if v['node']==node),None)
    if target is None:
        # One guard per node, so other guards can reach both occupied nodes.
        time.sleep(45);print('NO_TARGET_RL_ON_THIS_NODE',node,flush=True);return
    group=target['group'];task=target['task'];saved=ROOT/'paused_RL_v1'/group;done=saved/'PAUSED_ACCEPTANCE_V1.json'
    if done.exists():print('ALREADY_PAUSED',group,flush=True);return
    saved.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(saved/'LOCK').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    start=read(POOL/'claims'/task/'STARTED.json');expected=start['identity'];pid=expected['pid'];pgid=start['pgid']
    assert start['owner']['node']==node and expected['boot']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    current=identity(pid)
    assert all(current[k]==expected[k] for k in ['pid','start_ticks','boot','pid_namespace'])
    assert current['pgid']==pgid==pid and pgid!=os.getpgrp()
    assert 'b22_train_v14.py pool' in current['command'] and '--group '+group in current['command']
    run=ROOT/'runs'/group/'FORMAL_V1/formal';checkpoint=run/'recovery/LATEST.json'
    while True:
        d=read(checkpoint)
        if d['completed_updates']>=target['minimum_checkpoint_update']:break
        assert group_members(pgid),'target stopped before desired checkpoint'
        progress(d['completed_updates'],target['minimum_checkpoint_update'],'B22_wait_next_RL_checkpoint_'+group)
        time.sleep(1)
    # Stop before copying so rolling slots cannot be overwritten. The full
    # all-rank state was atomically published; a few post-checkpoint updates
    # may already have started and are explicitly not claimed as preserved.
    os.killpg(pgid,signal.SIGSTOP)
    stopping=stamp();d=read(checkpoint);source=Path(d['weights']['path']);assert sha(source)==d['weights']['sha256']
    dest=saved/f"U{d['completed_updates']:08d}_FULL_STATE.pt";assert not dest.exists()
    shutil.copyfile(source,dest);assert sha(dest)==d['weights']['sha256']
    save(saved/'CHECKPOINT_V1.json',dict(d,weights=ref(dest),source_rolling_checkpoint=ref(checkpoint),source_weights=d['weights']))
    import torch
    state=torch.load(dest,map_location='cpu',weights_only=False,mmap=True)
    assert state['world']==16 and state['completed_updates']==d['completed_updates']
    assert len(state['rank_rng'])==len(state['rank_call_counts'])==16
    assert all(set(v)=={'torch','cuda','numpy','python'} for v in state['rank_rng'])
    assert state['optimizer']['state'] and state['scaler'] and state['actor']
    assert state['config']==read(ROOT/'configs'/group/'FORMAL_V1.json')
    assert state['sampling']['cursor']==d['completed_updates'] and state['scheduler']['global_update']==d['completed_updates']
    members=group_members(pgid);assert pid in members
    save(saved/'STOP_INTENT_VERIFIED_V1.json',dict(time=stamp(),stopped_at=stopping,task=task,node=node,owner_identity=current,
        exact_process_group=pgid,members=members,checkpoint=ref(saved/'CHECKPOINT_V1.json'),
        user_requested_pause=True,no_node_or_launcher_stopped=True))
    # TERM is pending for stopped members until CONT delivers it. This does
    # not touch the compute-pool worker or any independent scoring task.
    os.killpg(pgid,signal.SIGTERM);os.killpg(pgid,signal.SIGCONT)
    deadline=time.monotonic()+120
    while group_members(pgid) and time.monotonic()<deadline:time.sleep(.25)
    assert not group_members(pgid),('owned_training_group_not_fully_exited',group_members(pgid))
    resume=["{python}",'-u','-B',str(ROOT/'code/b22_train_v14.py'),'pool','--group',group,
        '--trial','FORMAL_V1','--scope','formal','--resume',str(dest),'--target',str(target['original_target']),
        '--recovery-interval','64']
    save(done,dict(status='USER_PAUSED_RL_FULL_16_RANK_STATE_SAVED_AND_PROCESSES_EXITED',time=stamp(),group=group,
        task=task,node=node,saved_update=d['completed_updates'],checkpoint=ref(saved/'CHECKPOINT_V1.json'),
        weights=ref(dest),model_optimizer_scaler_all16_RNG_sampling_LR_verified=True,
        actual_training_process_group_exited=True,worker_and_node_retained=True,
        interrupted_task_may_report_FAILED_but_this_is_user_requested_not_scientific_failure=True,
        any_uncheckpointed_postpublication_work_not_claimed_as_saved=True,
        resume_requires_new_task_id_and_user_resume_instruction=True,resume_argv=resume,
        original_task=ref(POOL/'tasks'/(task+'.json')),original_configuration=ref(ROOT/'configs'/group/'FORMAL_V1.json')))
    print('USER_RL_PAUSE_VERIFIED',group,d['completed_updates'],str(dest),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--request',required=True);main(p.parse_args())
