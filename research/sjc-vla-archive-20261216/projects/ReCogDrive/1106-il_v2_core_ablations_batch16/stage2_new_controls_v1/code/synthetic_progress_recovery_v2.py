"""Resume only observed own progress failures, preserving immutable tasks and committed cases."""
from s215_common_v1 import *
import subprocess
POOL=Path('/mnt/workspace/compute-pool/pools/main');GROUP='b16_synthetic_progress_recovery_v2'

def result(ident):
    path=POOL/'results'/(ident+'.json')
    return read(path) if path.exists() else None

def submit(ident,gpu,cpu,mem,args,deps,codes=()):
    dest=ROOT/'resources/tasks'/f'{ident}.json'
    if dest.exists():return ident
    cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group',GROUP,
        '--gpus',str(gpu),'--cpus',str(cpu),'--mem-gb',str(mem),'--priority','5165','--stall-seconds','2400']
    for dep in deps:cmd+=['--after',dep]
    for code in codes:cmd+=['--code',str(code)]
    d=json.loads(subprocess.check_output(cmd+['--','{python}','-u','-B']+list(map(str,args)),text=True))
    save(dest,d);return ident

def progress_failure(logs):
    # Launchers reap their owned children before the public result exists.
    paths=list(logs.glob('**/rank*.log'))
    assert any('Progress cannot move backwards or change total' in p.read_text() for p in paths),str(logs)

def preserve_uncommitted(root):
    moved=[]
    for path in (root/'cases').iterdir():
        if (path/'COMPLETE.json').exists():continue
        assert not path.is_symlink() and path.resolve().is_relative_to(ROOT)
        destination=root/'preserved_uncommitted_progress_v2'/path.name
        destination.parent.mkdir(parents=True,exist_ok=True);assert not destination.exists()
        path.rename(destination);moved.append(str(destination))
    return moved

def domain_chain(short,domain):
    ids=[f'b16_{short}_generation_p{i:02d}_v1' for i in range(4)]
    states=[result(i) for i in ids]
    if not all(states):return None
    assert all(s['status'] in ['COMPLETE','FAILED'] for s in states)
    if all(s['status']=='COMPLETE' for s in states):
        return dict(label_merge=f'b16_{short}_component_labels_merge_v1',recovered=False,tasks=[])
    root=ROOT/'synthetic_generation_v1/formal'/domain
    progress_failure(root)
    uncommitted=preserve_uncommitted(root)
    before=[p for p in (root/'cases').glob('*/COMPLETE.json')]
    codes=[ROOT/'code'/p for p in ['synthetic_generation_v2.py','synthetic_generation_v1.py','synthetic_il_inputs_v1.py',
        'synthetic_pickle_compat_v1.py','s215_common_v1.py','synthetic_metric_v1.py']]
    tasks=[];shards=[]
    for index,(ident,state) in enumerate(zip(ids,states)):
        if state['status']=='COMPLETE':shards.append(ident);continue
        new=f'b16_{short}_generation_p{index:02d}_v2'
        shards.append(submit(new,16,160,768,[ROOT/'code/synthetic_generation_v2.py','launch','--domain',domain,
            '--shard',index,'--shards','4'],[f'b16_{short}_generation_real16_accept_v1'],codes));tasks.append(new)
    merged=submit(f'b16_{short}_generation_merge_v2',0,12,64,
        [ROOT/'code/synthetic_generation_v1.py','merge','--domain',domain],shards,codes);tasks.append(merged)
    labels=[]
    for i in range(4):
        labels.append(submit(f'b16_{short}_component_labels_p{i:02d}_v2',0,12,64,
            [ROOT/'code/synthetic_metric_v1.py','worker','--domain',domain,'--shard',i,'--shards','4','--workers','8'],
            [merged,f'b16_{short}_metric_cache_merge_v1'],codes))
    final=submit(f'b16_{short}_component_labels_merge_v2',0,12,64,
        [ROOT/'code/synthetic_metric_v1.py','merge','--domain',domain],labels,codes)
    tasks+=labels+[final]
    save(ROOT/'resources'/f'{short.upper()}_GENERATION_RECOVERY_V2.json',dict(status='SUBMITTED_PROGRESS_ONLY_SYNTHETIC_INFERENCE_RECOVERY',
        domain=domain,old_tasks=ids,old_results=[ref(POOL/'results'/(i+'.json')) for i in ids],
        prior_independently_committed_cases_preserved=len(before),
        uncommitted_case_folders_preserved_and_regenerated=uncommitted,
        prior_complete_rank_and_case_reuse=True,same_model_inputs_noise_and_metadata=True,
        real16_scientific_gate_reused=f'b16_{short}_generation_real16_accept_v1',
        process_progress_fix_covered_by_unequal16_child_DSW=True,tasks=tasks,one_writer_per_output=True,
        no_forged_completion_or_mutation_of_original_tasks=True))
    print('SYNTHETIC_PROGRESS_RECOVERY_SUBMITTED',domain,len(before),len(tasks),flush=True)
    return dict(label_merge=final,recovered=True,tasks=tasks)

def main():
    assert read(ROOT/'resources/SYNTHETIC_PROGRESS_DRIVER_DSW_ACCEPTANCE_V2.json')['status'].startswith('PASS')
    domains={};front=None;f_done=False
    while len(domains)<2 or not f_done:
        for short,domain in [('s216','enterprise'),('s217','SimScale')]:
            if short in domains:continue
            chain=domain_chain(short,domain)
            if chain is None:continue
            domains[short]=chain
            if short=='s216':
                if chain['recovered']:
                    prep=submit('b16_s216_current_IL_pair_cases_v2',0,12,64,[ROOT/'code/s216_pair_prepare_v1.py'],
                        [chain['label_merge']],[ROOT/'code/s216_pair_worker_v1.py'])
                else:prep='b16_s216_current_IL_pair_cases_v1'
                save(ROOT/'resources/S216_PAIR_PREP_DEPENDENCY_V2.json',dict(status='DECLARED_CURRENT_IL_PAIR_CASE_DEPENDENCY',task_id=prep,
                    source_label_merge=chain['label_merge'],no_duplicate_case_preparation=True))
        if front is None:
            oldgate='b16_s217_front_context_real16_v1';gate_state=result(oldgate)
            old='b16_s217_front_context_formal_v1';state=result(old)
            if gate_state and gate_state['status']=='FAILED':
                progress_failure(ROOT/'synthetic_front_context_v1/real16')
                preserve_uncommitted(ROOT/'synthetic_front_context_v1/real16')
                gate=submit('b16_s217_front_context_real16_v2',16,64,256,
                    [ROOT/'code/synthetic_front_context_v2.py','launch','--scope','real16'],['b16_s217_authoritative_source_eligibility_v2'],
                    [ROOT/'code/synthetic_front_context_v1.py',ROOT/'code/s215_common_v1.py'])
                gate_accept=submit('b16_s217_front_context_real16_accept_v2',0,12,64,
                    [ROOT/'code/synthetic_front_context_v1.py','accept','--scope','real16'],[gate])
                formal=submit('b16_s217_front_context_formal_v2',16,64,256,
                    [ROOT/'code/synthetic_front_context_v2.py','launch'],[gate_accept],
                    [ROOT/'code/synthetic_front_context_v1.py',ROOT/'code/s215_common_v1.py'])
                accepted=submit('b16_s217_front_context_formal_accept_v2',0,12,64,
                    [ROOT/'code/synthetic_front_context_v1.py','accept'],[formal])
                front=dict(recovered=True,accepted=accepted,real16_progress_failure_recovered=True)
                print('SYNTHETIC_FRONT_REAL16_AND_FORMAL_PROGRESS_RECOVERY_SUBMITTED',flush=True)
                state=None
            if state:
                assert state['status'] in ['COMPLETE','FAILED']
                if state['status']=='COMPLETE':front=dict(recovered=False,accepted='b16_s217_front_context_formal_accept_v1')
                else:
                    progress_failure(ROOT/'synthetic_front_context_v1/formal')
                    preserve_uncommitted(ROOT/'synthetic_front_context_v1/formal')
                    formal=submit('b16_s217_front_context_formal_v2',16,64,256,
                        [ROOT/'code/synthetic_front_context_v2.py','launch'],['b16_s217_front_context_real16_accept_v1'],
                        [ROOT/'code/synthetic_front_context_v1.py',ROOT/'code/s215_common_v1.py'])
                    accepted=submit('b16_s217_front_context_formal_accept_v2',0,12,64,
                        [ROOT/'code/synthetic_front_context_v1.py','accept'],[formal])
                    front=dict(recovered=True,accepted=accepted)
                    print('SYNTHETIC_FRONT_CONTEXT_PROGRESS_RECOVERY_SUBMITTED',flush=True)
        if 's217' in domains and front is not None and not f_done:
            if not domains['s217']['recovered'] and not front['recovered']:
                active={name:f'b16_s217_{name.lower()}_F_formal_v1' for name in ['REAL_EXTRA','SYN_EXTRA']}
                accepted='b16_s217_matched_extra_F_accept_v1'
            else:
                packed=submit('b16_s217_matched_extra_pack_v2',0,12,64,
                    [ROOT/'code/synthetic_front_context_v1.py','pack'],[front['accepted'],domains['s217']['label_merge']])
                active={}
                for name in ['REAL_EXTRA','SYN_EXTRA']:
                    cfg=ROOT/'S217_score_aux/configs'/(name+'_v2.json');short=name.lower()
                    active[name]=submit(f'b16_s217_{short}_F_formal_v2',16,96,384,
                        [ROOT/'code/s217_extra_launch_v1.py','--config',cfg],[packed,f'b16_s217_{short}_F_real16_v1'],
                        [ROOT/'code/s217_extra_score_v1.py'])
                accepted=submit('b16_s217_matched_extra_F_accept_v2',0,12,64,
                    [ROOT/'code/s217_extra_accept_v1.py'],list(active.values()))
            save(ROOT/'resources/S217_FORMAL_TASKS_ACTIVE_V2.json',dict(status='DECLARED_ACTUAL_MATCHED_EXTRA_F_TASK_IDENTITIES',
                tasks=active,acceptance=accepted,physics_labels_and_loss_unchanged=True,
                old_blocked_dependencies_retained_not_forged_complete=True))
            f_done=True
            print('SYNTHETIC_MATCHED_F_DEPENDENCIES_READY',active,flush=True)
        if len(domains)<2 or not f_done:time.sleep(60)
    save(ROOT/'resources/SYNTHETIC_PROGRESS_RECOVERY_TASK_GRAPH_V2.json',dict(status='SUBMITTED_OBSERVED_SYNTHETIC_PROGRESS_RECOVERIES_ONLY',
        domains=domains,front=front,no_original_code_or_task_mutated=True,scientific_kernels_unchanged=True,priority=5165))
    subprocess.run(['/mnt/workspace/compute-pool/bin/pool','watch','--group',GROUP],check=True)

if __name__=='__main__':main()
