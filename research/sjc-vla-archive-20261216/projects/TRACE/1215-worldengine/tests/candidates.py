"""Find observed vehicles tracked near ego over the entire BWM input window."""
from pathlib import Path
import pickle,json,os,numpy as np
d=json.load(open('receipts/logs.json'));a=json.load(open('receipts/navtrain-configs.json'))
available=Path(os.environ['WE_ASSETS'])/'navtrain/assets'
lookup={t:k for k in os.listdir(available) if (available/k/'video_scene_dict.pkl').exists() and k in a for t in a[k]['tokens']}
out=[]
for l in sorted(set(a[k]['log'] for k in lookup.values())):
 with open(d[l]['meta'],'rb') as f:frames=pickle.load(f)
 for i,x in enumerate(frames):
  t=x['token']
  if t not in lookup or i<4 or i+16>=len(frames):continue
  history=frames[i-4:i+17]
  speed=np.linalg.norm(x['ego_dynamic_state'][:2])
  sets=[]
  for y in history:
   z=y['anns']
   sets.append({v for v,b,k in zip(z['track_tokens'],z['gt_boxes'],z['gt_names']) if k=='vehicle' and np.linalg.norm(b[:2])<45})
  complete=set.intersection(*sets)
  if not complete:continue
  z=x['anns']
  for v,b,k,vel in zip(z['track_tokens'],z['gt_boxes'],z['gt_names'],z['gt_velocity_3d']):
   sp=np.linalg.norm(vel[:2])
   if v in complete and abs(b[0])<15 and abs(b[1])<5 and sp>.35:
    out.append([round(float(speed),2),t,i,round(float(sp),2),round(float(b[0]),2),round(float(b[1]),2),lookup[t]])
out.sort();print(len(out),len({r[1] for r in out}));print([r[:6] for r in out[:12]])
Path('work/nearby.json').write_text(json.dumps(out,indent=1))
