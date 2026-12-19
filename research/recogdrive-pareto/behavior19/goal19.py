"""Aim at a metric ego-frame terminal point in 4 s. Never return an unrelated endpoint."""
from planner19 import *
import planner19 as engine
import argparse
def to_goal(x,r,goal):
    empty=(np.empty((0,8,3),'f'),[])
    point=np.array(goal,float)
    target=point@propose.frame(x).T+x.o[:2]
    dest=int(g.lanes.lookup(r.m,target[None],True)[0])
    if dest not in [r.j,*r.adj]:return empty
    a=sh.line_locate_point(r.line,sh.Point(target))
    if not r.start+3<=a<=r.start+r.limit-.2:return empty
    th=r.curve(a,1);phi=np.arctan2(th[1],th[0]);dy=(target-r.curve(a))@[-np.sin(phi),np.cos(phi)]
    time=planner.T;u=time/4;v0=x.speed*np.cos(r.phi);vd=x.speed*np.sin(r.phi)
    plans=[]
    for diff in (-2.,0.,2.):
        v1=max(.3,(a-r.start)/2-v0+diff)
        s=(a-r.start)*(3*u**2-2*u**3)+4*v0*u*(1-u)**2-4*v1*u*u*(1-u)
        if np.diff(s,prepend=0.).min()<=0:continue
        for dur in (2.7,3.2,3.7,4.):
            lat=r.d0*(1-planner.blend(time/dur))+dur*vd*planner.slope(time/dur)+dy*planner.blend(time/dur)
            p=make(x,r,s[None],lat[None])[0]
            if np.linalg.norm(p[-1,:2]-point)>.25:continue
            p[-1,:2]=point
            plans.append(p)
    return (np.stack(plans),['point']*len(plans))if plans else empty
def requested(i,goal,tolerance):
    assert len(goal)==2 and np.isfinite(goal).all() and 0<tolerance<=2
    origin=engine.proposals
    try:
        engine.proposals=lambda x,r:to_goal(x,r,goal)
        row=engine.solve19(i)
    finally:engine.proposals=origin
    sols=row['labels']
    if sols:
        x=scene(i)
        paths=np.array([l['plan']for l in sols],'f')
        assert np.linalg.norm(paths[:,-1,:2]-goal,axis=1).max()<1e-4
        run=(sim(x.c,paths)[:,-1,:2]-x.o[:2])@propose.frame(x)
        for el,err in zip(sols,np.linalg.norm(run-goal,axis=1)):el['terminal_error_m']=float(err)
    return dict(row=i,goal_xy=list(goal),tolerance_m=tolerance,labels=[l for l in sols if l['terminal_error_m']<=tolerance])
def probe(i):
    x=scene(i);r=corridor(x)
    if not r or not r.adj:return []
    adj=r.adj[sorted(r.adj)[0]]
    s=min(4*x.speed,r.limit-1.2)
    xy=r.curve(r.start+s)
    goal=[]
    for key in (r.key,adj.id):
        target=sh.line_interpolate_point(r.m.line[key],sh.line_locate_point(r.m.line[key],sh.Point(xy)))
        point=(np.asarray(target.coords[0])[:2]-x.o[:2])@propose.frame(x)
        goal.append(requested(i,point,.75))
    return goal
def main():
    par=argparse.ArgumentParser();par.add_argument('--row',type=int);par.add_argument('--xy',nargs=2,type=float)
    par.add_argument('--tolerance',type=float,default=.75);par.add_argument('--check',action='store_true')
    args=par.parse_args();load19()
    if args.check:
        ids=[r['row']for r in map(json.loads,open(HERE19/'survey.jsonl'))if r['split']=='dev' and r['adj']>0 and r['speed']>=4 and r['sleft']>=3*r['speed']+2][:36]
        with mp.get_context('fork').Pool(2,initializer=init)as pool:
            res=pool.map(probe,ids)
        assert all(len(q)==2 for q in res)
        total=dict(frames=len(ids),requests=2*len(ids),tolerance=.75,
                stay=sum(bool(a['labels'])for a,b in res),neighbor=sum(bool(b['labels'])for a,b in res),
                both=sum(bool(a['labels'])and bool(b['labels'])for a,b in res))
        print(total);(HERE19/'goal.json').write_bytes(encode(total))
    else:
        if args.row is None or not args.xy:par.error('--row and --xy required')
        print(json.dumps(requested(args.row,args.xy,args.tolerance),allow_nan=False,default=lambda el:el.item()))
if __name__=='__main__':main()
