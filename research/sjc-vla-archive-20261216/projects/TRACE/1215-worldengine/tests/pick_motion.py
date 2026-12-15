import os,pickle,numpy as np,json
from pathlib import Path
a=Path(os.environ['WE_ASSETS'])/'navtrain/assets'
d=json.load(open('receipts/logs.json'));data={}
out=[]
for f in sorted(a.glob('*/video_scene_dict.pkl')):
 log,token=f.parent.name.rsplit('-',1)
 if log not in data:
  with open(d[log]['meta'],'rb') as inp:data[log]=pickle.load(inp)
 records=data[log]; i=next((n for n,r in enumerate(records) if r['token']==token),None)
 if i is None or i<4 or i+18>=len(records):continue
 z=records[i]['anns']; n=sum((np.linalg.norm(z['gt_velocity_3d'][:,:2],axis=1)>1.5)&(np.asarray(z['gt_names'])=='vehicle'))
 out.append([int(n),token,log,i])
out.sort(reverse=True);print(out[:4]);print(list(z['gt_names'])[:10]);Path('work/motion.json').write_text(json.dumps(out))
