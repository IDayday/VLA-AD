"""Use actual successful cache dependencies, preserving all v1/v2 task history."""
from s215_common_v1 import *
import synthetic_progress_recovery_v2 as previous
import subprocess,shutil,uuid
POOL=Path('/mnt/workspace/compute-pool/pools/main')
GROUP='b16_synthetic_progress_recovery_v2'
CACHE_MAP=ROOT/'resources/SYNTHETIC_CACHE_TASKS_ACTIVE_V3.json'

def result(ident):
    p=POOL/'results'/(ident+'.json');return read(p) if p.exists() else None

def submit(ident,gpu,cpu,mem,args,deps,codes=()):
    dest=ROOT/'resources/tasks'/(ident+'.json');actual=POOL/'tasks'/(ident+'.json')
    expected=['{python}','-u','-B']+list(map(str,args))
    if actual.exists():
        task=read(actual)
        norm=lambda values:[v.replace('{workspace}','/mnt/workspace') for v in values]
        assert norm(task['argv'])==norm(expected) and set(task['after'])==set(deps)
        assert task['group']==GROUP and task['resources']==dict(gpus=gpu,cpus=cpu,memory_gb=float(mem))
        if not dest.exists():save(dest,task)
        return ident
    cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group',GROUP,
        '--gpus',str(gpu),'--cpus',str(cpu),'--mem-gb',str(mem),'--priority','5165','--stall-seconds','2400']
    for dep in deps:cmd+=['--after',dep]
    for code in codes:cmd+=['--code',str(code)]
    task=json.loads(subprocess.check_output(cmd+['--']+expected,text=True));save(dest,task);return ident

def operational_map(path,value):
    # These two operational pointers are deliberately mutable; archive exact
    # prior bytes. No frozen configuration, result or queue definition changes.
    if path.exists():
        if all(read(path).get(key)==item for key,item in value.items()):return
        prior=ref(path);archive=ROOT/'resources/cache_worker_recovery_v3/previous_operational_maps'/(
            path.stem+'_'+prior['sha256']+'.json')
        archive.parent.mkdir(parents=True,exist_ok=True)
        if not archive.exists():shutil.copy2(path,archive)
        value['prior_operational_pointer_preserved']=ref(archive)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');os.replace(temporary,path)

def domain_chain(short,domain):
    domain_map=ROOT/'resources'/f'SYNTHETIC_CACHE_DOMAIN_{short.upper()}_V3.json'
    if domain_map.exists():cache=read(domain_map)
    elif CACHE_MAP.exists():cache=read(CACHE_MAP)['domains'].get(short)
    else:return None
    if cache is None:return None
    prior=ROOT/'resources'/f'{short.upper()}_ACTUAL_LABEL_CHAIN_V3.json'
    if prior.exists():
        record=read(prior);assert record['cache_merge']==cache['merge'];return record
    ids=[f'b16_{short}_generation_p{i:02d}_v1' for i in range(4)]
    states=[result(i) for i in ids]
    if not all(states):return None
    tasks=[]
    if all(s['status']=='COMPLETE' for s in states):
        merged=f'b16_{short}_generation_merge_v1'
    else:
        assert all(s['status'] in ['COMPLETE','FAILED'] for s in states)
        source=ROOT/'synthetic_generation_v1/formal'/domain
        previous.progress_failure(source)
        existing=[POOL/'tasks'/f'b16_{short}_generation_p{i:02d}_v2.json' for i in range(4)]
        if not any(p.exists() for p in existing):previous.preserve_uncommitted(source)
        codes=[ROOT/'code'/name for name in ['synthetic_generation_v2.py','synthetic_generation_v1.py',
            'synthetic_il_inputs_v1.py','synthetic_pickle_compat_v1.py','s215_common_v1.py','synthetic_metric_v1.py']]
        shards=[]
        for index,(ident,state) in enumerate(zip(ids,states)):
            if state['status']=='COMPLETE':shards.append(ident);continue
            recovered=f'b16_{short}_generation_p{index:02d}_v2'
            shards.append(submit(recovered,16,160,768,[ROOT/'code/synthetic_generation_v2.py','launch',
                '--domain',domain,'--shard',index,'--shards','4'],[f'b16_{short}_generation_real16_accept_v1'],codes))
            tasks.append(recovered)
        merged=submit(f'b16_{short}_generation_merge_v2',0,12,64,
            [ROOT/'code/synthetic_generation_v1.py','merge','--domain',domain],shards,codes)
        tasks.append(merged)
    # Old labels cannot run: their original cache merge has failed parents.
    for version in [1,2]:
        for part in range(4):
            assert not (POOL/'claims'/f'b16_{short}_component_labels_p{part:02d}_v{version}'/'STARTED.json').exists()
    labels=[]
    for part in range(4):
        labels.append(submit(f'b16_{short}_component_labels_p{part:02d}_v3',0,12,64,
            [ROOT/'code/synthetic_metric_v1.py','worker','--domain',domain,'--shard',part,
             '--shards','4','--workers','2'],[merged,cache['merge']],[ROOT/'code/synthetic_metric_v1.py']))
    final=submit(f'b16_{short}_component_labels_merge_v3',0,12,64,
        [ROOT/'code/synthetic_metric_v1.py','merge','--domain',domain],labels,[ROOT/'code/synthetic_metric_v1.py'])
    tasks+=labels+[final]
    record=dict(status='DECLARED_SYNTHETIC_ACTUAL_CACHE_AND_GENERATION_CHAIN',domain=domain,
        label_merge=final,generation_merge=merged,cache_merge=cache['merge'],tasks=tasks,
        original_results=[ref(POOL/'results'/(i+'.json')) for i in ids],
        original_failed_and_blocked_tasks_preserved=True,scientific_functions_unchanged=True)
    save(ROOT/'resources'/f'{short.upper()}_ACTUAL_LABEL_CHAIN_V3.json',record)
    print('ACTUAL_SYNTHETIC_LABEL_CHAIN_SUBMITTED',domain,cache['merge'],final,flush=True)
    return record

def main():
    domains={};front=None;f_done=False
    existing=POOL/'tasks/b16_s217_front_context_formal_accept_v2.json'
    if existing.exists():front=dict(recovered=True,accepted='b16_s217_front_context_formal_accept_v2')
    while len(domains)<2 or not f_done:
        for short,domain in [('s216','enterprise'),('s217','SimScale')]:
            if short in domains:continue
            chain=domain_chain(short,domain)
            if chain is None:continue
            domains[short]=chain
            if short=='s216':
                for version in [1,2]:
                    assert not (POOL/'claims'/f'b16_s216_current_IL_pair_cases_v{version}'/'STARTED.json').exists()
                prep=submit('b16_s216_current_IL_pair_cases_v3',0,12,64,[ROOT/'code/s216_pair_prepare_v1.py'],
                    [chain['label_merge']],[ROOT/'code/s216_pair_worker_v1.py'])
                operational_map(ROOT/'resources/S216_PAIR_PREP_DEPENDENCY_V2.json',dict(
                    status='DECLARED_CURRENT_IL_PAIR_CASE_DEPENDENCY',task_id=prep,
                    source_label_merge=chain['label_merge'],cache_dependency_version=3,
                    no_duplicate_case_preparation=True))
        if front is None:
            state=result('b16_s217_front_context_formal_v1')
            if state and state['status']=='COMPLETE':front=dict(recovered=False,accepted='b16_s217_front_context_formal_accept_v1')
            elif result('b16_s217_front_context_real16_v1') and result('b16_s217_front_context_real16_v1')['status']=='FAILED':
                raise RuntimeError('Front progress recovery tasks must be inspected before repeating preservation')
        if 's217' in domains and front is not None and not f_done:
            for version in [1,2]:
                for name in ['real_extra','syn_extra']:
                    assert not (POOL/'claims'/f'b16_s217_{name}_F_formal_v{version}'/'STARTED.json').exists()
                assert not (POOL/'claims'/f'b16_s217_matched_extra_pack_v{version}'/'STARTED.json').exists()
            packed=submit('b16_s217_matched_extra_pack_v3',0,12,64,
                [ROOT/'code/synthetic_front_context_v1.py','pack'],[front['accepted'],domains['s217']['label_merge']])
            active={}
            for name in ['REAL_EXTRA','SYN_EXTRA']:
                cfg=ROOT/'S217_score_aux/configs'/(name+'_v2.json');short=name.lower()
                assert result(f'b16_s217_{short}_F_real16_v1')['status']=='COMPLETE'
                active[name]=submit(f'b16_s217_{short}_F_formal_v3',16,96,384,
                    [ROOT/'code/s217_extra_launch_v1.py','--config',cfg],
                    [packed,f'b16_s217_{short}_F_real16_v1'],[ROOT/'code/s217_extra_score_v1.py'])
            accepted=submit('b16_s217_matched_extra_F_accept_v3',0,12,64,
                [ROOT/'code/s217_extra_accept_v1.py'],list(active.values()))
            operational_map(ROOT/'resources/S217_FORMAL_TASKS_ACTIVE_V2.json',dict(
                status='DECLARED_ACTUAL_MATCHED_EXTRA_F_TASK_IDENTITIES',tasks=active,acceptance=accepted,
                physics_labels_and_loss_unchanged=True,cache_dependency_version=3,
                old_blocked_dependencies_retained_not_forged_complete=True))
            f_done=True;print('ACTUAL_MATCHED_F_V3_DEPENDENCIES_READY',active,flush=True)
        if len(domains)<2 or not f_done:time.sleep(30)
    save(ROOT/'resources/SYNTHETIC_PROGRESS_RECOVERY_TASK_GRAPH_V3.json',dict(
        status='SUBMITTED_ACTUAL_SYNTHETIC_CACHE_GENERATION_AND_LABEL_RECOVERY_GRAPH',
        domains=domains,front=front,cache_recovery=ref(CACHE_MAP),
        no_original_code_or_task_mutated=True,scientific_kernels_unchanged=True,
        central_public_observer_remains_active=True))
    print('ALL_ACTUAL_SYNTHETIC_DEPENDENCIES_V3_SUBMITTED_CENTRAL_MONITOR_CONTINUES',flush=True)

if __name__=='__main__':main()
