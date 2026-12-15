"""Recover known progress-only failures using new immutable tasks and outputs."""
from s215_common_v1 import *
import argparse,fcntl,subprocess
POOL=Path('/mnt/workspace/compute-pool/pools/main')

def publish(path):
    lib=read(path);new=ROOT/'S214_native_random_recovery_v2'/f'C{lib["construction_seed"]}'
    old=ROOT/'S214_native_random'/f'C{lib["construction_seed"]}'
    accepted=read(new/'ACCEPTANCE.json');assert accepted['status']=='PASS_S214_COMPLETE_NATIVE_RANDOM_LIBRARY_SELECTION'
    for relative in ['formal/COMPLETE.json','ACCEPTANCE.json']:
        target=old/relative;target.parent.mkdir(parents=True,exist_ok=True)
        assert not target.exists() and not target.is_symlink()
        target.symlink_to(new/relative)
    save(new/'CANONICAL_PUBLICATION_V2.json',dict(status='PUBLISHED_VALIDATED_S214_V2_WITH_ORIGINAL_FAILURE_PRESERVED',
        accepted=ref(new/'ACCEPTANCE.json'),canonical=str(old/'ACCEPTANCE.json'),
        previous_logs_and_partial_rank_folders_untouched=True,weights_candidates_formula_protocol_unchanged=True,
        fix='Only parent reports public progress; child still writes own private LIVE.json'))
    print('S214_CORRECTED_FULL_POLICY_PUBLISHED',lib['construction_seed'],flush=True)

def main():
    assert read(ROOT/'resources/S214_PROGRESS_DSW_ACCEPTANCE_V2.json')['status']=='PASS_UNEQUAL_16_CHILD_TOTALS_SINGLE_PARENT_PROGRESS'
    configs=read(ROOT/'resources/S213_TASK_GRAPH_V1.json')['models'];pending=list(configs)
    records=[]
    while pending:
        for item in list(pending):
            old=f'b16_s214_{item["slug"]}_formal_v1';result=POOL/'results'/(old+'.json')
            if not result.exists():continue
            d=read(result)
            if d['status']=='COMPLETE':
                # A successful old calculation must never be overwritten.
                pending.remove(item);continue
            assert d['status']=='FAILED'
            transcript=(POOL/'claims'/old/'output.log').read_text()
            path=item['library']['path'];lib=read(path)
            logs=ROOT/'S214_native_random'/f'C{lib["construction_seed"]}/formal/launch'
            errors=[p.read_text() for p in logs.glob('rank*.log')]
            assert any('Progress cannot move backwards or change total' in x for x in errors)
            fresh=ROOT/'S214_native_random_recovery_v2'/f'C{lib["construction_seed"]}'
            with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                fresh.mkdir(parents=True,exist_ok=True)
                with (fresh/'DSW_V2.log').open('x') as handle:
                    subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/s214_score_v2.py'),'worker',
                        '--library',path,'--scope','DSW'],env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'),stdout=handle,stderr=subprocess.STDOUT,check=True)
            # Unequal totals reproduce the original race without GPU work;
            # verified child environments suppress only shared public writes.
            from s214_score_v2 import child_environment
            assert 'COMPUTE_POOL_RUN_DIR' not in child_environment('0')
            codes=[ROOT/'code'/x for x in ['s214_score_v2.py','s214_accept_v2.py','s215_common_v1.py']]
            codes+=[B16/'code/native_nav2_common_v1.py']
            def submit(suffix,gpu,cpu,mem,args,deps):
                ident=f'b16_s214_{item["slug"]}_{suffix}_v2'
                cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group','b16_s214_native_random_recovery_v2',
                    '--gpus',str(gpu),'--cpus',str(cpu),'--mem-gb',str(mem),'--priority','-120','--stall-seconds','1800']
                for dep in deps:cmd+=['--after',dep]
                for code in codes:cmd+=['--code',str(code)]
                receipt=json.loads(subprocess.check_output(cmd+['--','{python}','-u','-B']+list(map(str,args)),text=True))
                save(ROOT/'resources/tasks'/f'{ident}.json',receipt);return ident
            gate=submit('real16',16,64,384,[ROOT/'code/s214_score_v2.py','launch','--library',path,'--scope','real16'],[])
            formal=submit('formal',16,64,384,[ROOT/'code/s214_score_v2.py','launch','--library',path,'--scope','formal'],[gate])
            accept=submit('accept',0,12,96,[ROOT/'code/s214_accept_v2.py','--library',path],[formal])
            publication=submit('publish',0,12,32,[ROOT/'code/s214_recovery_v2.py','publish','--library',path],[accept])
            save(fresh/'RECOVERY_TASK_GRAPH_V2.json',dict(status='SUBMITTED_S214_PROGRESS_ONLY_RECOVERY',
                old_failed_task=old,old_failure=ref(result),old_all_children_reaped_by_finally=True,
                DSW=ref(fresh/'DSW/rank00/COMPLETE.json'),tasks=[gate,formal,accept,publication],
                new_output_directory=str(fresh),no_old_script_or_task_changed=True,protocol_unchanged=True))
            print('S214_NEW_V2_RECOVERY_SUBMITTED',item['slug'],flush=True);records.append(ref(fresh/'RECOVERY_TASK_GRAPH_V2.json'));pending.remove(item)
        if pending:time.sleep(60)
    save(ROOT/'resources/S214_RECOVERY_TASK_GRAPH_V2.json',dict(status='SUBMITTED_REQUIRED_S214_PROGRESS_RECOVERIES',records=records,
        original_queue_task_definitions_and_failures_preserved=True,no_pending_task_forged_complete=True))
    subprocess.run(['/mnt/workspace/compute-pool/bin/pool','watch','--group','b16_s214_native_random_recovery_v2'],check=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['watch','publish']);p.add_argument('--library');a=p.parse_args()
    publish(a.library) if a.action=='publish' else main()
