"""Equal-or-smaller checked proposal count vs coarse, with no QP and no obstacle feedback."""
from planner19 import *
import planner19 as pl
import test19 as run

def compact19(x,r):
    cap=json.loads(gzip.decompress(report.read(HERE19/'prior3'/(str(x.r['i'])+'.json.gz'))))['n']
    s=clocks(x,r);t=planner.T
    if not len(s)or not cap:return np.empty((0,8,3),'f'),[]
    # Interleave branches by distance. No accepted label or reward is read to choose a target.
    s=s[np.argsort(abs(s[:,-1]-4*x.speed),kind='stable')]
    vd=x.speed*np.sin(r.phi);natural=r.d0*(1-planner.blend(t/3))+3*vd*planner.slope(t/3)
    columns=[np.broadcast_to(natural,s.shape)];names=['stay']
    for end,inner in [(3.35,0.),(4.,-.44),(2.70,0.)]:
        for adj in r.adj.values():
            d=planner.blend(t/end);goal=np.interp(s,adj.ts,adj.dist)+inner*adj.side
            columns.append(goal*d+r.d0*(1-d)+end*vd*planner.slope(t/end));names.append('change')
    for adj in r.adj.values():
        u=(t/3.45).clip(0,1)
        via=adj.side*(np.interp(s[:,2],adj.ts,adj.sep)[:,None]+.97)
        columns.append(natural+(via-natural)*np.sin(np.pi*u)**2-adj.side*.4*planner.blend(2*u-1));names.append('return')
    lat=np.stack(columns,axis=1).reshape(-1,8)[:cap]
    return make(x,r,np.repeat(s,len(columns),axis=0)[:cap],lat),(names*len(s))[:cap]
if __name__=='__main__':
    pl.proposals=compact19
    run.run('hold','budget3',0,6)
