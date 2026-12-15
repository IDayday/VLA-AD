"""Four baseline/implementation identities and complete stage-three evidence."""
from ob_common_v1 import *
import numpy as np,csv


def main():
 sys.path.insert(0,str(S2/'code'))
 from ic_summarize_v1 import intervals,stats
 official=read(ROOT/'acceptance/OFFICIAL_BASELINE_V1.json');graph=read(ROOT/'acceptance/GRAPH_RAW_TIMING_V1.json');test=read(ROOT/'acceptance/FULL_TEST_EQUIVALENCE_V1.json')
 assert test['status']=='PASS_S3_FULL_TEST_CHOICES_AND_ALL_FIVE_G_TRAJECTORIES_BITWISE_EQUIVALENT'
 assert graph['latency_target_met']
 old=read(S2/'analysis/SUMMARY_V2.json');quality=read(S2/'manifests/QUALITY_REFERENCES_V1.json');rows=[]
 for name,src,flops,score,source in [
  ('OFFICIAL_IL_BASE',official['primary'],official['steady_request_FLOPs']['mean'],quality['TEST_ePDMS']['IL_BASE'],ref(ROOT/'acceptance/OFFICIAL_BASELINE_V1.json')),
  ('CACHED_IL_BASE',old['models'][0],old['models'][0]['FLOPs']['mean'],quality['TEST_ePDMS']['IL_BASE'],ref(S2/'analysis/SUMMARY_V2.json')),
  ('MAIN_REFERENCE',old['models'][1],old['models'][1]['FLOPs']['mean'],quality['TEST_ePDMS']['K32_MAIN'],ref(S2/'analysis/SUMMARY_V2.json')),
  ('MAIN_GRAPH',graph['primary'],graph['steady_request_FLOPs']['mean'],test['original_ePDMS'],ref(ROOT/'acceptance/GRAPH_RAW_TIMING_V1.json'))]:
  values=dict(name=name,P50_ms=src['P50_ms'] if 'P50_ms' in src else src['timing']['P50'],P95_ms=src['P95_ms'] if 'P95_ms' in src else src['timing']['P95'],
   peak_allocated_bytes=src['peak_allocated_bytes'],peak_reserved_bytes=src['peak_reserved_bytes'],FLOPs_per_request=flops,
   TEST_ePDMS=score,source=source,new_measurement=name in ['OFFICIAL_IL_BASE','MAIN_GRAPH'])
  values.update(allocated_GB=values['peak_allocated_bytes']/1e9,allocated_GiB=values['peak_allocated_bytes']/2**30,
   reserved_GB=values['peak_reserved_bytes']/1e9,reserved_GiB=values['peak_reserved_bytes']/2**30,TFLOP_per_request=flops/1e12,PFLOP_per_request=flops/1e15)
  rows.append(values)
 for row in rows:
  for name,target in [('official',rows[0]),('cached_Base',rows[1]),('old_main',rows[2])]:
   row['delta_'+name+'_P50_ms']=row['P50_ms']-target['P50_ms'];row['delta_'+name+'_P95_ms']=row['P95_ms']-target['P95_ms'];row['ratio_'+name+'_P50']=row['P50_ms']/target['P50_ms']
 # Reconcile all 33 A trajectories on the raw 128 panel against stage two.
 p=read(S2/'manifests/PROTOCOL.json');lookup={}
 for rank in range(16):
  file=read(ROOT/f'full_TEST/graph/rank{rank:02}/COMPLETE.json')['arrays']['path']
  with np.load(file) as archive:
   indices=archive['indices'];actions=archive['A_trajectories']
   for j,index in enumerate(indices):
    if int(index) in p['main_indices']:lookup[int(index)]=actions[j].copy()
 assert len(lookup)==128
 comparisons=[]
 for index in p['main_indices']:
  rank=p['main_indices'].index(index)%16;q=S2/f'profiles_v4/formal/K32_MAIN/rank{rank:02}/case{index:06d}.json';d=read(q)
  reference=np.asarray(d['candidate_capture']['candidate_behavior_trajectories'])[0]
  error=float(abs(lookup[index]-reference).max());assert error<2e-4
  comparisons.append(dict(index=index,candidates=33,maximum_A_error=error,source=ref(q)))
 save(ROOT/'acceptance/ALL_33_PANEL_CANDIDATES_V1.json',dict(status='PASS_S3_ALL_33_A_CANDIDATES_ON_RAW_128_PANEL',time=stamp(),rows=comparisons,
  maximum_error=max(v['maximum_A_error'] for v in comparisons),new_implementation_full_TEST_cache_matches_old_raw_panel=True))
 stages=[];timing_rows=read(ROOT/'main_graph_timing_v2/formal/card00/K32_MAIN/TIMINGS.json')['rows'];parsed=[intervals(v) for v in timing_rows]
 for label in sorted({k for v in parsed for k in v['per_stage_ms']}):
  value=stats([v['per_stage_ms'].get(label,0.) for v in parsed]);stages.append(dict(label=label,**value))
 # Scene-paired timing samples are not paired allocations or training seeds.
 official_rows=read(ROOT/'official_timing/formal/card00/TIMINGS.json')['rows'];where={(r['index'],r['repetition']):r['end_to_end_ms'] for r in official_rows}
 paired={i:[] for i in p['main_indices']}
 for row in timing_rows:paired[row['index']].append(row['end_to_end_ms']-where[(row['index'],row['repetition'])])
 means=np.asarray([np.mean(paired[i]) for i in p['main_indices']]);rng=np.random.default_rng(2026111403);draw=rng.integers(0,128,(2000,128))
 value=dict(status='PASS_S3_FOUR_ROUTE_COST_AND_EQUIVALENCE_SUMMARY',time=stamp(),models=rows,graph_stage_intervals=stages,
  genuine_overlap_ms=stats([v['overlap_ms'] for v in parsed]),unattributed_ms=stats([v['unattributed_ms'] for v in parsed]),
  scene_paired_mean_delta_ms=float(means.mean()),scene_paired_timing_mean_CI95=np.quantile(means[draw].mean(1),[.025,.975]).tolist(),
  paired_scenes_not_same_allocation=True,timing_target_met=graph['latency_target_met'],
  score_vector_maximum_log_score_error=test['maximum_score_error'],score_head_logit_maximum_error=test['maximum_logit_error'],
  all_final_60730_trajectories_bitwise_equal=True,maximum_true_ePDMS_error=0.,main_not_retrained=True,
  old_main_reference_not_retimed=True,no_more_engineering_variants_after_target=True,
  graph_allocated_statistic_not_a_total_private_workspace_footprint=True,
  scientific_sources=[ref(ROOT/'acceptance'/n) for n in ['OFFICIAL_BASELINE_V1.json','GRAPH_RAW_TIMING_V1.json','FULL_TEST_EQUIVALENCE_V1.json','ALL_33_PANEL_CANDIDATES_V1.json']],
  stage_two_snapshot=ref(ROOT/'source_audit/SECOND_STAGE_REPORT.html'))
 save(ROOT/'analysis/SUMMARY_V1.json',value)
 with (ROOT/'analysis/FOUR_ROUTE_METRICS_V1.csv').open('x',newline='') as f:
  fields=[k for k in rows[0] if k!='source'];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows([{k:v for k,v in row.items() if k!='source'} for row in rows])
 print('B21_S3_ALL_REQUIRED_SUMMARY_ACCEPTED',[(r['name'],r['P50_ms']) for r in rows],flush=True)


if __name__=='__main__':main()
