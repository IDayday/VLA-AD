"""Join only current camera identifiers and ego observations in the existing evaluation order."""
import os,sqlite3,pickle,json,fcntl,time,numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
Z=Path(__file__).resolve().parent;D=Z.parent
cams=['CAM_F0','CAM_B0','CAM_L0','CAM_R0']
def group(batch):
 rows=pickle.load(open(batch[0][1],'rb'));out=[]
 for t,path,i,files,ego in batch:
  r=rows[i+3]
  assert r['token']==t and path==batch[0][1]
  images=[str(Path(os.environ['NAVTEST_CAMERAS'])/r['cams'][c]['data_path']) for c in cams]
  assert all(images[j]==files[c] for j,c in enumerate(cams) if c!='CAM_B0') and all(Path(x).is_file() for x in images)
  state=sum([ego[k] for k in ['ego_pose','ego_velocity','ego_acceleration','driving_command']],[])
  assert len(state)==11 and np.isfinite(state).all()
  out.append((t,dict(images=images,ego=state)))
 return out
with (Z/'inputs.lock').open('a') as f:
 fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (Z/'inputs.json').exists():raise SystemExit
 db=D.parent/'qwen_drive_64_wta_20261128/data/navtest_native_export/scenes.sqlite'
 with np.load(D/'research_v21/paired.npz') as a:t,l=a['tokens'].tolist(),a['logs'].tolist()
 c=sqlite3.connect('file:'+str(db)+'?mode=ro',uri=True)
 grouped={}
 for k,n in zip(t,l):
  v=json.loads(c.execute('select payload from scenes where token=?',(k,)).fetchone()[0])
  assert v['token']==k and v['log_name']==n and v['partition']=='evaluation'
  grouped.setdefault(n,[]).append((k,v['log_path'],v['start_frame'],v['images'][-1],v['ego_statuses'][-1]))
 c.close();assert len(grouped)==136
 with ProcessPoolExecutor(12) as pool:rows=dict(p for g in pool.map(group,grouped.values()) for p in g)
 assert len(rows)==len(t)==12146
 f=Z/'observations.jsonl'
 with f.open('w') as fp:
  for k,n in zip(t,l):fp.write(json.dumps(dict(token=k,log=n,**rows[k]))+'\n')
 (Z/'inputs.json').write_text(json.dumps(dict(source=str(db),scenes=len(t),cameras=cams,time=time.time(),groups=len(grouped))))
