import os,json,sqlite3,numpy as np,math,pickle
from pathlib import Path
D=json.load(open('receipts/logs.json'));a=json.load(open('receipts/navtrain-configs.json'))
base=Path(os.environ['WE_ASSETS'])/'navtrain/assets'
out={}
for log in sorted(set(a[k.name]['log'] for k in base.iterdir() if k.name in a))[:5]:
 f=Path(D[log]['db']);conn=sqlite3.connect(f.as_uri()+'?mode=ro&immutable=1',uri=True)
 arr=np.array(conn.execute('select e.timestamp,e.x,e.y,e.qw,e.qx,e.qy,e.qz,e.vx,e.vy from lidar_pc l join ego_pose e on l.ego_pose_token=e.token order by e.timestamp').fetchall())
 conn.close()
 t,x,y,w,i,j,k,vx,vy=arr.T
 h=np.arctan2(2*(w*k-i*j),1-2*(j*j+k*k))
 v=vx+1j*vy;global_v=v*np.exp(1j*h);poses=x+1j*y
 a0=10;dt=(t[2*a0:]-t[:-2*a0])/1e6
 finite=(poses[2*a0:]-poses[:-2*a0])/dt
 valid=(dt>.95)&(dt<1.05)&(np.abs(finite)>1.)
 result={}
 for label,pred in [('direct',v),('rotate',global_v)]:
  diff=np.abs(pred[a0:-a0]-finite)[valid]
  result[label]=[len(diff),float(np.median(diff)),float(np.quantile(diff,.95))]
 out[log]=result
print(out)
Path('receipts/velocity.json').write_text(json.dumps(out,indent=1))
