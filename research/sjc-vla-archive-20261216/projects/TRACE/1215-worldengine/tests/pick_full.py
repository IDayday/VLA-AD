import os,pickle,numpy as np,json
from pathlib import Path
a=Path(os.environ['WE_ASSETS'])/'navtrain/assets'
d=json.load(open('receipts/logs.json'));data={};out=[]
for f in sorted(a.glob('*/video_scene_dict.pkl')):
 log,token=f.parent.name.rsplit('-',1)
 if log not in data:
  with open(d[log]['meta'],'rb') as inp:data[log]=pickle.load(inp)
 records=data[log]; i=next((n for n,r in enumerate(records) if r['token']==token),None)
 if i is None or i<4 or i+16>=len(records):continue
 z=records[i]['anns']
 def active(y,dist):
  a=y['anns'];return {k for k,v,name,b in zip(a['track_tokens'],a['gt_velocity_3d'],a['gt_names'],a['gt_boxes']) if name=='vehicle' and np.linalg.norm(b[:2])<dist}
 before=set.intersection(*[active(y,75) for y in records[i-3:i+17]])
 speeds={k:np.linalg.norm(v[:2]) for k,v in zip(z['track_tokens'],z['gt_velocity_3d'])}
 keep=before & active(records[i],45)
 score=sum(speeds.get(k,0)>1 for k in keep)
 if score:out.append([int(score),token,log,i])
out.sort(reverse=True);print(out[:5]);Path('work/fullmotion.json').write_text(json.dumps(out))
