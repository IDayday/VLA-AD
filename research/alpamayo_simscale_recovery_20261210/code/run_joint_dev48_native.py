#!/usr/bin/env python3
"""Audit contexts, score common candidates, compare two held-out scorers."""
import hashlib,json,lzma,os,pickle,sqlite3,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
sys.path[:0]=['/mnt/project/navhard-recovery-research-20261124T170555Z/repos/navsim','/mnt/project/navhard-recovery-research-20261124T170555Z/repos/ChainFlow-VLA/nuplan-devkit','/mnt/project/DriveVLA-M0']
from navsim.common.enums import SceneFrameType
R=Path(__file__).resolve().parent
D=R/'paired_recovery_20261208/systematic_recovery_method/joint_paired_quality_pilot/dev48'
rows=json.loads((D/'manifest.json').read_text())['recovery_dev']
def write(path,obj):
 t=path.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(path)
def state(s,**kw):write(D/'native_coordinator.json',dict(state=s,time=time.time(),**kw))
def sha(a):return hashlib.sha256(np.ascontiguousarray(a,dtype=np.float64).tobytes()).hexdigest()
def run(shard,count,out,limit=None):
 cmd=[sys.executable,str(R/'label_recovery_candidates.py'),'--manifest',str(D/'manifest.json'),'--population','recovery_dev','--candidates',str(D/'control/candidates'),'--contexts',str(R/'full_recovery_contexts_v2'),'--contexts-by-round','--output',str(out),'--shard-index',str(shard),'--shard-count',str(count)]
 if limit:cmd+=['--limit',str(limit)]
 env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',NUPLAN_MAPS_ROOT='/mnt/navsim/maps',NUPLAN_MAP_VERSION='nuplan-maps-v1.0',OPENSCENE_DATA_ROOT='/mnt/navsim',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 f=(D/f'native_shard_{shard:02d}_{count}.log').open('wb');p=subprocess.Popen(cmd,stdout=f,stderr=f,stdin=subprocess.DEVNULL,env=env);return p,f
try:
 identity=json.loads((D/'candidate_identity.json').read_text())
 if len(rows)!=48 or identity['state']!='passed' or identity['identical_candidate_sets']!=48:raise ValueError('candidate identity gate')
 if (D/'native_labels').exists() or (D/'native_smoke').exists():raise ValueError('refuse overwrite')
 state('auditing_contexts');items=[]
 for row in rows:
  tok=row['token'];rnd=row['recovery_round'];path=R/'full_recovery_contexts_v2'/f'round{rnd}'/'contexts'/f'{tok}.pkl.xz';blob=path.read_bytes();ctx=pickle.loads(lzma.decompress(blob))
  db=R/'data/recovery_full'/f'round{rnd}'/'scenes.sqlite'
  with sqlite3.connect('file:'+str(db)+'?mode=ro',uri=True) as con: hit=con.execute('select payload,source_log from scenes where token=?',(tok,)).fetchone()
  if not hit or hit[1]!=row['source_log']:raise ValueError('source manifest mismatch '+tok)
  rawpath=Path(json.loads(hit[0])['log_path'])
  with rawpath.open('rb') as f:raw=pickle.load(f)
  if raw[3]['token']!=tok or ctx.scene_type!=SceneFrameType.SYNTHETIC or not ctx.log_name.startswith(row['source_log']+'-') or ctx.ego_state.time_point.time_us!=raw[3]['timestamp'] or ctx.human_trajectory is not None:raise ValueError('context mismatch '+tok)
  items.append(dict(token=tok,source_log=row['source_log'],context_sha256=hashlib.sha256(blob).hexdigest(),timestamp=int(raw[3]['timestamp'])))
 write(D/'native_context_audit.json',dict(state='passed',states=len(items),items=items))
 state('smoke');p,f=run(0,1,D/'native_smoke',1);rc=p.wait();f.close()
 if rc or json.loads((D/'native_smoke/report_000.json').read_text())['state']!='passed':raise ValueError('native smoke failed')
 state('labeling',shards=16,states=48);jobs=[run(i,16,D/'native_labels') for i in range(16)]
 errors=[]
 for i,(p,f) in enumerate(jobs):
  rc=p.wait();f.close();rep=D/'native_labels'/f'report_{i:03d}.json'
  if rc or not rep.exists() or json.loads(rep.read_text())['state']!='passed':errors.append(i)
 if errors:raise ValueError('native labeling shards failed '+str(errors))
 records=[]
 for row,item in zip(rows,items):
  tok=row['token'];path=R/'full_recovery_contexts_v2'/f"round{row['recovery_round']}"/'contexts'/f'{tok}.pkl.xz'
  if hashlib.sha256(path.read_bytes()).hexdigest()!=item['context_sha256']:raise ValueError('context changed')
  with np.load(D/'control/candidates'/f'{tok}.npz',allow_pickle=False) as c,np.load(D/'native_labels'/f'{tok}.npz',allow_pickle=False) as z:
   h=sha(c['trajectories']);q=z['v2_single_frame_total'];comp=z['v2_component_values'];w=z['v2_weighted_metric_weights'];val=z['v2_weighted_metrics'];prod=z['v2_multiplicative_product']
   if str(z['token'].item())!=tok or str(z['candidate_sha256'].item())!=h or q.shape!=(64,) or comp.shape!=(64,8) or not z['v2_component_mask'].all() or not np.allclose(14*q,prod*(val[:,:4]*w[:,:4]).sum(-1),atol=2e-5,rtol=0):raise ValueError('score identity/decomposition '+tok)
   safe=(comp[:,(0,1,2,3,5)]>=.999).all(-1);v={}
   for n in ('control','paired_delta'):
    with np.load(D/n/'scores'/f'{tok}.npz',allow_pickle=False) as s:
     idx=int(s['selected_index']);
     if str(s['token'].item())!=tok or str(s['candidate_sha256'].item())!=h or idx!=int(s['scores'].argmax()):raise ValueError('scorer identity')
     v[n]=dict(selected_index=idx,selected_q=float(q[idx]),oracle_q=float(q.max()),selected_five_gates=bool(safe[idx]),any_safe_candidate=bool(safe.any()))
   records.append(dict(token=tok,source_log=row['source_log'],models=v))
 rng=np.random.default_rng(42);draw=rng.integers(0,len(records),(5000,len(records)));metrics={}
 for field in ('selected_q','oracle_q','selected_five_gates','any_safe_candidate'):
  a=np.array([r['models']['control'][field] for r in records],float);b=np.array([r['models']['paired_delta'][field] for r in records],float);d=b-a
  metrics[field]=dict(control=float(a.mean()),paired_delta=float(b.mean()),difference=float(d.mean()),source_log_bootstrap95=np.quantile(d[draw].mean(1),[.025,.975]).tolist())
 changed=[r for r in records if r['models']['control']['selected_index']!=r['models']['paired_delta']['selected_index']]
 out=dict(state='passed',states=len(records),source_logs=len({r['source_log'] for r in records}),changed_selections=len(changed),metrics=metrics,scope='Held-out source-log recovery single-frame native scoring; exact common candidate hash; no EC or official NavHard. Source model pretraining exposure unknown.')
 write(D/'native_records.json',records);write(D/'native_summary.json',out);state('complete',states=len(records),changed_selections=len(changed))
except Exception as e:
 state('failed',error=repr(e),trace=traceback.format_exc()[-3000:]);raise
