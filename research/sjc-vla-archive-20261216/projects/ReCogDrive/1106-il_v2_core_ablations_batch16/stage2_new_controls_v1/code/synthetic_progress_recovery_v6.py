"""Fresh checked launcher plus actual cache IO-recovery dependencies; kernels frozen."""
from s215_common_v1 import *
from synthetic_progress_recovery_v5 import submit,result,operational_map,POOL

def generation(short,domain):
 out=ROOT/'synthetic_generation_v1/formal'/domain
 prior=[]
 for version in [1,2]:
  for part in range(4):
   ident=f'b16_{short}_generation_p{part:02d}_v{version}';r=result(ident)
   assert r and r['status'] in ['FAILED','COMPLETE'];prior.append(ref(POOL/'results'/(ident+'.json')))
 gate=f'b16_{short}_generation_real16_accept_v3'
 exists=any((POOL/'tasks'/f'b16_{short}_generation_p{i:02d}_v3.json').exists() for i in range(4))
 moved=[]
 if not exists:
  for folder in (out/'cases').iterdir():
   if (folder/'COMPLETE.json').exists():continue
   assert not folder.is_symlink() and folder.resolve().is_relative_to(ROOT)
   dest=out/'preserved_uncommitted_recovery_v3'/folder.name;dest.parent.mkdir(parents=True,exist_ok=True)
   assert not dest.exists();folder.rename(dest);moved.append(str(dest))
  save(ROOT/'resources/generation_launcher_recovery_v3'/f'{short}_FORMAL_REUSE_V3.json',dict(
   status='PRIOR_LAUNCHERS_TERMINATED_NEW_WRITER_DECLARED',prior_results=prior,
   committed_cases_preserved=sum(1 for _ in (out/'cases').glob('*/COMPLETE.json')),
   partial_folders_preserved=moved,no_model_or_source_population_change=True))
 codes=[ROOT/'code'/f for f in ['synthetic_generation_v3.py','synthetic_il_inputs_v1.py','synthetic_pickle_compat_v1.py','s215_common_v1.py']]
 parts=[submit(f'b16_{short}_generation_p{i:02d}_v3',16,160,768,
  [ROOT/'code/synthetic_generation_v3.py','launch','--domain',domain,'--shard',i,'--shards','4'],[gate],codes) for i in range(4)]
 return submit(f'b16_{short}_generation_merge_v3',0,12,64,
  [ROOT/'code/synthetic_generation_v3.py','merge','--domain',domain],parts,codes)

def main():
 ds=read(ROOT/'synthetic_generation_v3/DSW/SimScale/workers/rank000.json')
 assert ds['status']=='COMPLETE_SYNTHETIC_GENERATION_RANK' and ds['identity']['all_action_head_tensors_exact']
 assert ds['fixture_comparisons'][0]['maximum_G_trajectory_error']==0.
 gens={short:generation(short,domain) for short,domain in [('s216','enterprise'),('s217','SimScale')]}
 print('FRESH_LAUNCHER_FORMAL_DAGS_SUBMITTED_BOTH_DOMAINS',gens,flush=True)
 domains={};f_done=False
 while len(domains)<2 or not f_done:
  for short,domain in [('s216','enterprise'),('s217','SimScale')]:
   if short in domains:continue
   p=ROOT/'resources'/f'SYNTHETIC_CACHE_DOMAIN_{short.upper()}_V4.json'
   if not p.exists():continue
   cache=read(p);labels=[]
   for version in [1,2,3]:
    for part in range(4):assert not (POOL/'claims'/f'b16_{short}_component_labels_p{part:02d}_v{version}'/'STARTED.json').exists()
   for part in range(4):
    labels.append(submit(f'b16_{short}_component_labels_p{part:02d}_v4',0,12,64,
     [ROOT/'code/synthetic_metric_v1.py','worker','--domain',domain,'--shard',part,'--shards','4','--workers','8'],
     [gens[short],cache['merge']],[ROOT/'code/synthetic_metric_v1.py']))
   merged=submit(f'b16_{short}_component_labels_merge_v4',0,12,64,
    [ROOT/'code/synthetic_metric_v1.py','merge','--domain',domain],labels,[ROOT/'code/synthetic_metric_v1.py'])
   record=dict(status='DECLARED_SYNTHETIC_ACTUAL_CACHE_AND_GENERATION_CHAIN',domain=domain,
    label_merge=merged,generation_merge=gens[short],cache_merge=cache['merge'],
    labels=labels,original_failed_and_blocked_tasks_preserved=True,scientific_functions_unchanged=True)
   save(ROOT/'resources'/f'{short.upper()}_ACTUAL_LABEL_CHAIN_V4.json',record);domains[short]=record
   if short=='s216':
    for version in [1,2,3]:assert not (POOL/'claims'/f'b16_s216_current_IL_pair_cases_v{version}'/'STARTED.json').exists()
    prep=submit('b16_s216_current_IL_pair_cases_v4',0,12,64,[ROOT/'code/s216_pair_prepare_v1.py'],[merged],[ROOT/'code/s216_pair_worker_v1.py'])
    operational_map(ROOT/'resources/S216_PAIR_PREP_DEPENDENCY_V2.json',dict(status='DECLARED_CURRENT_IL_PAIR_CASE_DEPENDENCY',
     task_id=prep,source_label_merge=merged,cache_dependency_version=4,no_duplicate_case_preparation=True))
   print('ACTUAL_LABELS_AND_PAIR_PREPARATION_DECLARED',domain,merged,flush=True)
  if 's217' in domains and not f_done:
   front='b16_s217_front_context_formal_accept_v2';assert (POOL/'tasks'/(front+'.json')).exists()
   for version in [1,2,3]:
    for name in ['real_extra','syn_extra']:assert not (POOL/'claims'/f'b16_s217_{name}_F_formal_v{version}'/'STARTED.json').exists()
    assert not (POOL/'claims'/f'b16_s217_matched_extra_pack_v{version}'/'STARTED.json').exists()
   pack=submit('b16_s217_matched_extra_pack_v4',0,12,64,[ROOT/'code/synthetic_front_context_v1.py','pack'],[front,domains['s217']['label_merge']])
   tasks={}
   for name in ['REAL_EXTRA','SYN_EXTRA']:
    key=name.lower();gate=f'b16_s217_{key}_F_real16_v1';assert result(gate)['status']=='COMPLETE'
    tasks[name]=submit(f'b16_s217_{key}_F_formal_v4',16,96,384,
     [ROOT/'code/s217_extra_launch_v1.py','--config',ROOT/'S217_score_aux/configs'/(name+'_v2.json')],
     [pack,gate],[ROOT/'code/s217_extra_score_v1.py'])
   accepted=submit('b16_s217_matched_extra_F_accept_v4',0,12,64,[ROOT/'code/s217_extra_accept_v1.py'],list(tasks.values()))
   operational_map(ROOT/'resources/S217_FORMAL_TASKS_ACTIVE_V2.json',dict(status='DECLARED_ACTUAL_MATCHED_EXTRA_F_TASK_IDENTITIES',
    tasks=tasks,acceptance=accepted,physics_labels_and_loss_unchanged=True,cache_dependency_version=4,
    old_blocked_dependencies_retained_not_forged_complete=True));f_done=True
   print('MATCHED_REAL_SYNTHETIC_F_ACTUAL_DEPENDENCIES_DECLARED',tasks,flush=True)
  if len(domains)<2 or not f_done:time.sleep(30)
 save(ROOT/'resources/SYNTHETIC_PROGRESS_RECOVERY_TASK_GRAPH_V4.json',dict(
  status='SUBMITTED_ACTUAL_CHECKED_LAUNCHER_AND_CACHE_RECOVERY_GRAPH',domains=domains,
  current_DSW_actual_parity=ref(ROOT/'synthetic_generation_v3/DSW/SimScale/workers/rank000.json'),
  all_scientific_kernels_models_noise_and_populations_unchanged=True,no_old_task_or_result_mutated=True))
 print('ALL_SYNTHETIC_ACTUAL_V4_DEPENDENCIES_SUBMITTED_PUBLIC_OBSERVER_CONTINUES',flush=True)
if __name__=='__main__':main()
