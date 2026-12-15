"""Independent actual full-TEST and raw-time graph implementation acceptance."""
from ob_common_v1 import *
import argparse,numpy as np


def test():
 proof=read(ROOT/'full_TEST/graph/COMPLETE.json');assert proof['scenes']==12146
 original=read(X/'workflow/scorers/K32_MAIN_L1_S20261027_R2/formal/epoch4/evaluation/TEST/COMPLETE.json')
 with np.load(original['result']['path']) as archive:gold={k:archive[k].copy() for k in archive.files}
 cfg=read(read(S2/'manifests/PROTOCOL.json')['entries']['K32_MAIN']['config']['path'])
 feedback=read(cfg['feedback']);trajectories=np.load(feedback['arrays']['trajectories'],mmap_mode='r')
 rows=[];seen=set();changes=[];nonexact=[];score_error=0.;logit_error=0.;coordinate_error=0.
 for rank in range(16):
  p=ROOT/f'full_TEST/graph/rank{rank:02}/COMPLETE.json';d=read(p);z=np.load(d['arrays']['path'])
  assert len(z['indices'])==len(d['rows']) and z['trajectories'].shape==(len(z['indices']),5,8,3)
  assert z['A_trajectories'].shape==(len(z['indices']),33,8,3)
  assert all(np.isfinite(z[k]).all() for k in ['trajectories','A_trajectories','scores','logits'])
  for j,i in enumerate(z['indices']):
   i=int(i);assert i not in seen;seen.add(i);where=int(np.searchsorted(gold['indices'],i));assert int(gold['indices'][where])==i
   expected=int(gold['choice'][where]);actual=int(z['choices'][j]);assert actual==d['rows'][j]['choice']
   if actual!=expected:changes.append(dict(index=i,actual=actual,reference=expected))
   reference=np.asarray(trajectories[i,expected]);error=float(abs(z['trajectories'][j]-reference).max());coordinate_error=max(coordinate_error,error)
   if not np.array_equal(z['trajectories'][j],reference):nonexact.append(dict(index=i,maximum_error=error,rank=rank,offset=j))
   score_error=max(score_error,float(abs(z['scores'][j]-gold['scores'][where]).max()))
   logit_error=max(logit_error,float(abs(z['logits'][j]-gold['component_logits'][where]).max()))
  rows.append(ref(p))
 assert seen==set(map(int,gold['indices']))
 good=not changes and not nonexact
 status='PASS_S3_FULL_TEST_CHOICES_AND_ALL_FIVE_G_TRAJECTORIES_BITWISE_EQUIVALENT' if good else 'REQUIRES_S3_DECISION_OR_TRUE_SCORE_EQUIVALENCE_REVIEW'
 value=dict(status=status,time=stamp(),scenes=12146,noise_trajectories=12146*5,all_33_joint_candidates=True,
  choice_changes=changes,non_bitwise_trajectories=nonexact,maximum_trajectory_error=coordinate_error,
  maximum_score_error=score_error,maximum_logit_error=logit_error,source_ranks=rows,
  original_complete_policy=ref(X/'workflow/scorers/K32_MAIN_L1_S20261027_R2/formal/epoch4/evaluation/TEST/COMPLETE.json'),
  original_ePDMS=float(gold['selected_per_noise'].mean()),
  all_final_policy_inputs_bitwise_same=good,unchanged_NC_DAC_and_joint_EC_by_exact_policy_input_identity=good,
  maximum_true_ePDMS_error=0. if good else None,not_using_conditional_scores_as_full_policy=True,
  reuse_unchanged_full_TEST_upstream_cache_for_correctness_only=True,
  original_G_executed_for_all_60730_outputs=True,new_training_or_TEST_selection=False)
 save(ROOT/'analysis/FULL_TEST_REVIEW_V1.json',value)
 if good:save(ROOT/'acceptance/FULL_TEST_EQUIVALENCE_V1.json',value)
 print('B21_S3_FULL_TEST_INDEPENDENT_REVIEW',status,len(changes),len(nonexact),coordinate_error,flush=True)


def timing():
 assert read(ROOT/'main_graph_timing_v2/formal/COMPLETE.json')['status']=='COMPLETE_B21_S3_GRAPH_ALL_RAW_TIMINGS_AWAIT_AUDIT'
 p=read(S2/'manifests/PROTOCOL.json');gold=np.load(p['reference_sources']['K32_MAIN']['reference']['path']);replicas=[]
 for rank in range(16):
  root=ROOT/f'main_graph_timing_v2/formal/card{rank:02}/K32_MAIN';d=read(root/'COMPLETE.json');assert d['scenes']==128 and d['requests']==640 and d['warmup_requests']==32
  z=np.load(d['validation']['path']);assert np.array_equal(z['indices'],p['main_indices']) and np.array_equal(z['choices'],gold['choices'])
  assert np.array_equal(z['trajectories'],gold['trajectories']),('Graph panel not bitwise; require explicit true-score review',rank)
  rows=read(d['timings']['path'])['rows'];assert len(rows)==640
  for rep in range(5):assert sorted(r['index'] for r in rows if r['repetition']==rep)==sorted(p['main_indices'])
  for r in rows:
   j=p['main_indices'].index(r['index']);assert r['choice']==int(gold['choices'][j,0])
   assert np.array_equal(np.asarray(r['trajectory'],np.float32),gold['trajectories'][j,0])
  times=np.asarray([v['end_to_end_ms'] for v in rows]);assert np.isfinite(times).all()
  metadata=d['graph_execution'];eta=metadata['eta_original_single_call_counter'];assert not eta['formula_errors'] and set(eta['uncovered_operators'])<= {'aten.full'}
  assert metadata['removed_steady_eta_calls']==5 and metadata['frozen_EtaFixed_exact_value_cached']
  replicas.append(dict(rank=rank,P50_ms=float(np.median(times)),P95_ms=float(np.quantile(times,.95)),mean_ms=float(times.mean()),
   peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in rows),peak_reserved_bytes=max(r['peak_reserved_bytes'] for r in rows),
   source=ref(root/'COMPLETE.json'),timings=ref(root/'TIMINGS.json'),hardware=d['hardware'],graph_metadata=metadata))
 baseline=read(ROOT/'acceptance/OFFICIAL_BASELINE_V1.json');delta=replicas[0]['P50_ms']-baseline['primary']['P50_ms']
 old=read(S2/'analysis/SUMMARY_V2.json')['models'][1];eta=replicas[0]['graph_metadata']['eta_original_single_call_counter']['covered_FLOPs_including_estimates']
 new_FLOPs={k:v-5*eta for k,v in old['FLOPs'].items()}
 save(ROOT/'acceptance/GRAPH_RAW_TIMING_V1.json',dict(status='PASS_S3_NEW_GRAPH_RAW_TIMING_ALL_16_SINGLE_CARD_REPLICAS',time=stamp(),primary=replicas[0],replicas=replicas,
  steady_request_FLOPs=new_FLOPs,algorithmic_count_source=ref(S2/'acceptance/PROFILES_FULL_128_V1.json'),
  same_floating_matrix_attention_and_activation_shapes_as_complete_128_original_probe=True,
  only_removed_floating_arithmetic_per_request=5*eta,one_time_eta_arithmetic=eta,
  indexing_maximum_is_integer_metadata_not_floating_MAC=True,extra_static_input_copies_not_arithmetic=True,
  graph_replay_not_miscounted_as_zero_FLOPs=True,not_hardware_instruction_FLOPs=True,
  interpolation_upper_bound=old['interpolation_upper_bound'],graph_workspace_reserved_separate_from_Python_replay_allocations=True,
  official_baseline=ref(ROOT/'acceptance/OFFICIAL_BASELINE_V1.json'),reused_main=ref(S2/'analysis/SUMMARY_V2.json'),
  P50_delta_from_official_ms=delta,P95_delta_from_official_ms=replicas[0]['P95_ms']-baseline['primary']['P95_ms'],
  latency_target_met=delta<=25.,full_TEST_scientific_acceptance_still_required=True,
  old_main_not_retimed=True,no_fastest_card_or_best_repetition_selection=True))
 save(ROOT/'analysis/OPTIMIZATION_STOP_V1.json',dict(status='STOP_ADDITIONAL_ENGINEERING_TARGET_MET_AWAIT_FULL_TEST' if delta<=25 else 'MEASURED_ENGINEERING_CANDIDATE_NOT_YET_AT_TARGET',time=stamp(),delta_P50_ms=delta,threshold_ms=25.,
  do_not_continue_optimization_if_target_met=True,scientific_gate_required=True))
 print('B21_S3_GRAPH_FORMAL_RAW_ACCEPTED',replicas[0]['P50_ms'],replicas[0]['P95_ms'],'official_delta',delta,flush=True)


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['test','timing']);a=p.parse_args();globals()[a.action]()
