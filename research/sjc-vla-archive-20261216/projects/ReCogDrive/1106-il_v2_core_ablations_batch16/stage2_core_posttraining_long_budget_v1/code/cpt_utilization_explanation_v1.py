"""Read-only alignment of existing cloud minute data and actual pool task windows.

No cloud query, GPU calculation, task mutation or model/evaluation changes.
The measured metric is platform accelerator duty, not model FLOPs utilization.
"""
from cpt_common_v1 import *
import gzip,re,statistics,collections


def ts(value):return datetime.datetime.fromisoformat(value.replace('Z','+00:00')).timestamp()


def main():
 folder=ROOT/'resources/utilization_explanation_v1';folder.mkdir(exist_ok=False)
 groups=[W/'1110-posttrained_base_repair_workflow_batch19/stage2/resources/replacement_nodes_v1',ROOT/'resources/new_nodes_lifecycle_v1',ROOT/'resources/additional_nodes_lifecycle_v1']
 points={};sources=[]
 for group in groups:
  candidates=[d for d in (group/'analysis/gpu_utilization_lifetime_v1').iterdir() if (d/'SUMMARY.json').exists()]
  latest=max(candidates,key=lambda p:p.name)
  for p in (latest/'metrics').glob('*.json.gz'):
   with gzip.open(p,'rt') as f:d=json.load(f)
   points[p.name.removesuffix('.json.gz')]={int(t/1000):float(v) for t,v in d['points']}
   sources.append(ref(p))
 pool=Path('/mnt/workspace/compute-pool/pools/main');training={}
 for exp in ['S248','S249','S250','S251']:
  c=read(ROOT/'analysis'/exp/'COSTS_V1.json')
  for t in c['per_task']:
   if t['training'] and t['scope']=='formal' and t['status']=='COMPLETE':training[t['task']]=exp
 buckets=collections.defaultdict(list);omitted=[];tasks=[]
 for p in sorted((pool/'tasks').glob('b16_cpt_s*.json')):
  ident=p.stem;match=re.match(r'b16_cpt_s(248|249|250|251)_',ident)
  if not match:continue
  exp='S'+match.group(1);task=read(p)
  if task['resources']['gpus']!=16:continue
  if ident in training:category=exp+'_training'
  elif '_plans_' in ident:
   category=('SFT' if exp in ['S248','S250'] else 'GRPO')+'_evaluation_'+('4process' if 'cpt_eval_validated_dispatch_v1.py' in str(task['argv']) else 'legacy')
  else:continue
  start=pool/'claims'/ident/'STARTED.json';end=pool/'results'/(ident+'.json')
  if not start.exists() or not end.exists() or read(end)['status']!='COMPLETE':continue
  a,b=read(start),read(end);job=a['owner']['instance_id']
  if job not in points:omitted.append(dict(task=ident,reason='No matching existing telemetry cache',job=job));continue
  begin,finish=ts(a['time']),ts(b['time']);lo,hi=begin+120,finish-60
  # A cloud timestamp is the right edge of its minute. Use only full minutes
  # strictly inside the trimmed task; do not charge loading to steady compute.
  rights=list(range((int(lo)//60+2)*60,(int(hi)//60)*60+1,60)) if hi>lo else []
  samples=[(t,points[job][t]) for t in rights if t in points[job]]
  if not samples:continue
  buckets[category].extend(v for _,v in samples)
  tasks.append(dict(task=ident,category=category,job=job,begin=a['time'],end=b['time'],allocation_wall_seconds=finish-begin,
   expected_full_steady_minutes=len(rights),observed_full_steady_minutes=len(samples),
   observed_mean=statistics.mean(v for _,v in samples),source_task=ref(p),started=ref(start),ended=ref(end)))
 result=[]
 for key,samples in sorted(buckets.items()):
  same=[t for t in tasks if t['category']==key];n=sum(t['expected_full_steady_minutes'] for t in same)
  result.append(dict(category=key,tasks=len(same),observed_minutes=len(samples),coverage_percent=100*len(samples)/n,
   platform_mean_on_observed_steady_minutes=statistics.mean(samples),minimum=min(samples),maximum=max(samples),
   fraction_minutes_at_least90_percent=100*sum(x>=90 for x in samples)/len(samples)))
 parallel=read(ROOT/'engineering/evaluation_parallel_true16_v2/COMPLETE.json');comparisons=[]
 for r in parallel['rows']:
  t=r['timing'];comparisons.append(dict(experiment=r['experiment'],processes=r['processes_per_GPU'],scenes=r['scenes'],
   full_wall_seconds=t['full_launch_wall_seconds'],steady_scenes_per_second=t['steady_scenes_per_second'],peak_device_GiB=t['device0_observed_peak_used_GiB']))
 value=dict(status='PASS_EXISTING_TELEMETRY_TASK_WINDOW_ALIGNMENT',time=stamp(),metric='JOB_GPU_ACCELERATOR_DUTTY_UTIL',
  start_trim_seconds=120,end_trim_seconds=60,whole_minutes_only=True,metric_timestamps_are_right_edges=True,
  no_new_measurement_or_model_change=True,not_MFU_or_peak_TFLOPS=True,rows=result,tasks=tasks,omitted=omitted,
  real16_concurrency_comparisons=comparisons,sources=sources,
  limitations=['Minute samples cannot identify CPU wait, communication or GPU kernel causes.','These are current long-course task windows, not every historical experiment.','Short evaluations with no complete trimmed minute are excluded; full launch timing is separately preserved.'])
 save(folder/'COMPLETE.json',value)
 print(json.dumps(dict(rows=result,omitted=omitted,real16_comparisons=comparisons),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
