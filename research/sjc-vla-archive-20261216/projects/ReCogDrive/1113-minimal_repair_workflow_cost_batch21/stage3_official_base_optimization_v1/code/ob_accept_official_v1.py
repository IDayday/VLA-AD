"""Independent full-panel official-code, FLOPs and true-score acceptance."""
from ob_common_v1 import *
import numpy as np,concurrent.futures,multiprocessing


def metric_init():
 setup('native_true_metric')
 sys.path.insert(0,str(B16/'stage2_paper_supplement_v1/code'))
 import stage2_raw_cost_v3 as source
 source.ROOT=ROOT;source.metric_initializer()
 global metric_source
 metric_source=source


def metric_one(item):
 index,actual,reference=item
 return metric_source.metric_case((index,np.asarray(actual),np.asarray(reference)))


def check_counts(c):
 allowed={'aten.full','aten.masked_fill','aten.masked_fill_','aten.randn','aten.randn_like','aten.upsample_bicubic2d'}
 assert not c['formula_errors'] and set(c['uncovered_operators'])<=allowed,c['uncovered_operators']
 return c['covered_FLOPs_including_estimates']


def main():
 p=read(S2/'manifests/PROTOCOL.json');gold=np.load(p['reference_sources']['IL_BASE']['reference']['path']);lookup={int(i):j for j,i in enumerate(gold['indices'])}
 replicas=[];items=[];seen=set();maxerror=0.
 for rank in range(16):
  root=ROOT/f'official_timing/formal/card{rank:02}';d=read(root/'COMPLETE.json');assert d['scenes']==128 and d['requests']==640 and d['warmup_requests']==32
  metadata=d['official_runtime'];assert metadata['official_compute_trajectory'] and metadata['lm_head_kept'] and metadata['loaded_head_exact'] and not metadata['head_cross_step_cache']
  z=np.load(d['validation']['path']);assert np.array_equal(z['indices'],p['main_indices']) and np.array_equal(z['choices'],np.zeros((128,5),dtype=np.int64))
  assert np.array_equal(z['reference'],gold['trajectories'])
  error=float(abs(z['trajectories']-z['reference']).max());assert error<2e-4;maxerror=max(maxerror,error)
  for j,i in enumerate(z['indices']):
   actual=z['trajectories'][j];reference=z['reference'][j];identity=(int(i),actual.tobytes())
   if identity not in seen and (not np.array_equal(actual,reference) or not items):items.append((int(i),actual,reference))
   seen.add(identity)
  rows=read(d['timings']['path'])['rows'];assert len(rows)==640
  for rep in range(5):assert sorted(r['index'] for r in rows if r['repetition']==rep)==sorted(p['main_indices'])
  values=np.array([r['end_to_end_ms'] for r in rows]);assert np.isfinite(values).all()
  replicas.append(dict(rank=rank,P50_ms=float(np.median(values)),P95_ms=float(np.quantile(values,.95)),mean_ms=float(values.mean()),
   peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in rows),peak_reserved_bytes=max(r['peak_reserved_bytes'] for r in rows),
   source=ref(root/'COMPLETE.json'),timings=ref(root/'TIMINGS.json'),hardware=d['hardware'],initial_model_peak_allocated_bytes=d['initial_model_peak_allocated_bytes']))
 proof=read(ROOT/'official_profiles_v2/formal/COMPLETE.json');assert sorted(v['index'] for v in proof['rows'])==sorted(p['main_indices'])
 counts=[];stages={};sources=[];profile_max=0.
 for v in proof['rows']:
  rank=p['main_indices'].index(v['index'])%16;path=ROOT/f'official_profiles_v2/formal/rank{rank:02}/case{v["index"]:06d}.json';raw=read(path)
  total=sum(check_counts(c) for group in raw['full_counts'].values() for c in group)
  for group in raw['full_stage_counts'].values():
   for c in group:check_counts(c)
  assert total==v['total']['model_algorithmic_FLOPs'] and v['matrix_residual']==0 and v['scalar_residual']>=0;counts.append(total)
  for k,values in v['stages'].items():stages.setdefault(k,[]).append(values['model_algorithmic_FLOPs'])
  for key in ['reference_trajectory','profiled_trajectory','stage_profiled_trajectory']:
   actual=gold['trajectories'][lookup[v['index']]].copy();actual[0]=v[key];reference=gold['trajectories'][lookup[v['index']]]
   error=float(abs(actual-reference).max());assert error<2e-4;profile_max=max(profile_max,error)
   if not np.array_equal(actual,reference):items.append((v['index'],actual,reference))
  sources.append(ref(path))
 with concurrent.futures.ProcessPoolExecutor(12,mp_context=multiprocessing.get_context('spawn'),initializer=metric_init) as pool:metrics=list(pool.map(metric_one,items,chunksize=1))
 assert metrics
 main_reference=read(S2/'analysis/SUMMARY_V2.json')['models'][1];delta=main_reference['timing']['P50']-replicas[0]['P50_ms']
 save(ROOT/'acceptance/OFFICIAL_BASELINE_V1.json',dict(status='PASS_S3_PURE_OFFICIAL_BASE_RAW_128_AND_16_REPLICAS_FLOPS_TRUE_SCORE',time=stamp(),
  primary=replicas[0],replicas=replicas,steady_request_FLOPs=dict(mean=float(np.mean(counts)),median=float(np.median(counts)),P95=float(np.quantile(counts,.95))),
  per_module_mean_FLOPs={k:float(np.mean(v)) for k,v in stages.items()},interpolation_upper_bound=268435456,
  maximum_timing_trajectory_error=maxerror,maximum_profile_trajectory_error=profile_max,maximum_true_ePDMS_error=max(r['maximum_ePDMS_error'] for r in metrics),
  official_true_metric_checks=metrics,profile_counter_sources=sources,profile_source=ref(ROOT/'official_profiles_v2/formal/COMPLETE.json'),
  official_source=ref(ROOT/'source_audit/OFFICIAL_PACKAGE_V1.json'),no_custom_model_optimization=True,
  reused_main_reference=ref(S2/'analysis/SUMMARY_V2.json'),reused_main_P50_ms=main_reference['timing']['P50'],
  reused_main_minus_official_P50_ms=delta,already_satisfies_25_ms=delta<=25.,new_optimization_needed=delta>25.,
  main_reference_not_retimed=True,not_the_same_allocation_as_reused_main=True,
  scalar_estimates_not_hardware_instruction_measurements=True))
 print('B21_S3_OFFICIAL_BASELINE_ACCEPTED',replicas[0]['P50_ms'],replicas[0]['P95_ms'],float(np.mean(counts))/1e12,'main_delta',delta,flush=True)


if __name__=='__main__':main()
