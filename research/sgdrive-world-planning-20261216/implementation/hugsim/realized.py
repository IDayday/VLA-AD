"""Trace-only diagnostics. Never change simulator, official scores, or the student's inputs."""
from pathlib import Path
import json,pickle,csv,sys
import numpy as np
from collections import Counter
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def global_xy(xy,pose):
 c=np.cos(pose[:,2]);s=np.sin(pose[:,2])
 return np.einsum('nij,nkj->nki',np.stack((c,-s,s,c),axis=-1).reshape(-1,2,2),xy)+pose[:,None,:2]
def case(p):
 r=read(p);d=p.parent/r['attempt'];n=r['steps']
 with np.load(d/'student.npz') as z:
  plans=z['trajectories'][:,:,:2].astype(float);t=z['timestamps']
 with (d/'infos.pkl').open('rb') as f:hist=pickle.load(f)
 with (d/'data.pkl').open('rb') as f:steps=pickle.load(f)[0]['frames']
 assert len(hist)==len(steps)==n
 assert np.array_equal(t,[v['timestamp'] for v in hist]) and np.array_equal(t+.25,[v['time_stamp'] for v in steps])
 poses=np.array([v['ego_box'] for v in hist]+[steps[-1]['ego_box']])[:,[0,1,6]]
 assert np.allclose(poses[1:],np.array([v['ego_box'] for v in steps])[:,[0,1,6]],rtol=0,atol=1e-7)
 orig=global_xy(plans,poses[:-1]);post=global_xy(plans,poses[1:])
 stored=np.array([v['planned_traj']['traj'] for v in steps])
 assert stored.shape==(n,7,3) and np.allclose(stored[:,:,:2],post[:,:7],atol=1e-6,rtol=0)
 log=set((d/'simulation.log').read_text().splitlines())
 fg='Collision with foreground' in log;bg='Collision with background' in log
 clash=fg or bg;stop='foreground' if fg else 'background' if bg else 'finish' if 'Complete' in log else 'other'
 detail=read(d/'eval.json')['details']
 assert len(detail)==n
 nc=np.array([detail[str(float(s+.25))]['nc'] for s in t])
 ttc=np.array([detail[str(float(s+.25))]['ttc'] for s in t])
 v=np.array([f['ego_velo'] for f in hist])
 m=dict(case=p.parent.name,termination=stop,collision=int(clash),steps=n,seconds=n*.25,init_v=v[0],end_v=v[-1],v=float(v.mean()),
        displacement=np.linalg.norm(poses[1:,:2]-poses[:-1,:2],axis=1).sum(),origin_shift_m=np.linalg.norm(orig[:,0]-post[:,0],axis=-1).mean(),
        first_plan_nc=nc[0],last_second_nc=nc[-4:].mean(),last_second_ttc=ttc[-4:].mean(),
        final_speed_mean=v[-4:].mean(),**r['scores'])
 for i in [1,4]:
  k=2*i
  # Executed distance after successive replans. Consecutive 2 Hz forecasts compared at a common absolute time.
  m[f'error_{k}ticks_m']=np.linalg.norm(orig[:n-k+1,i-1]-poses[k:,:2],axis=1).mean() if n>=k else None
  m[f'replan_{k}ticks_m']=np.linalg.norm(orig[:-2,i]-orig[2:,i-1],axis=1).mean() if n>2 else None
 return m
def summarize(rows):
 def avg(k):
  a=[r[k] for r in rows if r[k] is not None]
  return dict(n=len(a),mean=float(np.mean(a)) if a else None)
 return dict(n=len(rows),steps=sum(r['steps'] for r in rows),counts=dict(Counter(r['termination'] for r in rows)),
             collision_within_history=sum(r['collision'] and r['steps']<=6 for r in rows),
             stationary_last_s=sum(r['final_speed_mean']<.5 for r in rows),
             last_s_nc_pass=sum(r['last_second_nc']==1 for r in rows),
             last_s_nc_fail=sum(r['last_second_nc']==0 for r in rows),
             **{k:avg(k) for k in rows[0] if k not in ('case','termination','steps')})
def run(tag):
 assert tag in ['corrected','guard','intent','noiserank']
 out=D/tag
 if (out/'trace.json').exists():return
 jobs=sorted((out/'runs/rl').glob('*/complete.json'))
 assert len(jobs)==436
 rows=[case(p) for p in jobs]
 assert len({r['case'] for r in rows})==436
 with (out/'trace.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 data={'all':summarize(rows)}
 for k in ['foreground','background','finish','other']:
  a=[r for r in rows if r['termination']==k]
  if a:data[k]=summarize(a)
 if tag!='corrected':
  with (D/'corrected/trace.csv').open() as f:base={r['case']:r for r in csv.DictReader(f)}
  data['transitions']=dict(Counter(base[r['case']]['termination']+' to '+r['termination'] for r in rows))
  data['gained_safe']=sum(int(base[r['case']]['collision']) and not r['collision'] for r in rows)
  data['lost_safe']=sum(not int(base[r['case']]['collision']) and r['collision'] for r in rows)
 t=out/'trace.tmp';t.write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda x:x.item()));t.replace(out/'trace.json')
 for k in ['all','foreground','background','finish']:
  if k in data:print(k,{x:(round(v['mean'],3) if isinstance(v,dict) and v.get('mean') is not None else v) for x,v in data[k].items() if x in ['n','steps','counts','collision_within_history','stationary_last_s','last_s_nc_pass','last_s_nc_fail','v','end_v','error_8ticks_m','replan_8ticks_m','origin_shift_m']})
if __name__=='__main__':run(sys.argv[1])
