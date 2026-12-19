"""Constrain lateral passage and settling in *both* reference and tracker coordinates."""
from context19 import *
import planner
import model as qp
def solve_via(x,r,s,make):
    if not r.adj or not len(s):return [],[]
    time8=np.arange(1,9)*.5
    modes=[];starts=[]
    v=x.speed*np.sin(r.phi);natural=r.d0*(1-planner.blend(time8/3))+3*v*planner.slope(time8/3)
    for k,adj in r.adj.items():
        # A route-centered counterfactual gives the first intervening traffic conflict.
        for index in np.unique([np.argmin(abs(s[:,-1]-x.speed*4)),max(0,len(s)//2-2),len(s)-1]):
            st=s[index];center=make(x,r,st[None],natural[None])
            z0=sim(x.c,center)
            ct=body_sweeps(x.c,z0)[0]
            hits=[j for j,tree in enumerate(x.objects)if len(tree)and len(tree.query(ct[j],predicate='dwithin',distance=.1))]
            pivot=int(np.clip(np.median(hits),16,22))if hits else 19
            if st[-1]>15.:
                modes.append((adj,True,pivot))
                amp=adj.side*(np.interp(st[3],adj.ts,adj.sep)+1.)
                starts.append(make(x,r,st[None],(natural+(amp-natural)*np.sin(np.pi*np.minimum(time8/3.65,1))**2)[None])[0])
            if abs(r.d0)<.35:
                modes.append((adj,False,pivot))
                starts.append(make(x,r,st[None],(natural+(adj.side*1.24-natural)*np.sin(np.pi*np.minimum(time8/3.25,1))**2)[None])[0])
    if not starts:return [],[]
    initial=p=np.stack(starts).astype(float)
    scale=np.tile([.13,.22,.033],8);eps=.03;diff=np.diag(scale).reshape(24,8,3)*eps
    out=[];tags=[]
    for trial in range(3):
        batch=np.concatenate([p[:,None],p[:,None]+diff],axis=1)
        pl=plan_dynamics(x,batch.reshape(-1,8,3)).reshape(len(p),25,41,-1)
        z=sim(x.c,batch.reshape(-1,8,3)).reshape(len(p),25,41,-1)
        fresh=p.copy()
        for j,(adj,full,tau) in enumerate(modes):
            a=z[j];b0=pl[j]
            q=qp.Subproblem(eps,2.7-.35*trial);qp.physics(q,x,batch[j],a,a[0],capdist=1.75)
            for path,peak in [(a,tau+3),(b0,tau-2)]:
                pts=sh.points(path[0,:,:2])
                s0=sh.line_locate_point(r.line,pts)
                station=np.clip(s0,r.start,r.start+r.limit)
                xy=r.curve(station);u=r.curve(station,1);th=np.arctan2(u[:,1],u[:,0])
                normal=np.stack([-np.sin(th),np.cos(th)],1)*adj.side
                lat=((path[:,:,:2]-xy[None])*normal[None]).sum(2)
                d=np.interp(station-r.start,adj.ts,adj.sep)
                if full:
                    sl=slice(peak-3,peak+4)
                    q.upper(-lat[:,sl],-d[sl]-.68,1)
                    q.upper(lat[:,sl],d[sl]+1.58,0)
                else:
                    sl=slice(peak-1,peak+2)
                    q.upper(-lat[:,sl],-.965,1)
                    q.upper(lat[:,3:],d[3:]-.15,0)
                lim=.55 if full else .29
                q.upper(lat[:,35:],lim,2);q.upper(-lat[:,35:],lim,2)
                q.ls(lat[:,38:],1.25)
                q.ls(wrap(path[:,-1,2]-th[-1]),20.)
                if trial==1:qp.envelope(q,x,path,obs_gap=.14)
            # Heading consistency between knots and the geometric tangent.
            positions=np.concatenate([np.zeros((25,1,2)),batch[j,:,:,:2]],axis=1)
            delta=np.gradient(positions,.5,axis=1,edge_order=2)[:,1:]
            tang=wrap(batch[j,:,:,2]-np.arctan2(delta[:,:,1],delta[:,:,0]))
            q.ls(tang,9.)
            q.upper(tang,.105,3);q.upper(-tang,.105,3)
            err=np.linalg.norm(a[:,:,:2]-b0[:,:,:2],axis=2)
            q.upper(err,1.975);q.upper(err.mean(1),.988)
            q.upper(abs(wrap(a[:,:,2]-b0[:,:,2])),.34)
            q.ls(np.diff(a[:,:,5],axis=1),.10);q.ls(np.diff(a[:,:,9],axis=1),.30)
            q.ls(batch[j,:,:,:2]-initial[j,:,:2],.045)
            step,ok=q.step()
            if not ok:continue
            fresh[j]=p[j]+(step*scale).reshape(8,3)
            if trial>=1:
                out.append(fresh[j].astype('f'));tags.append('via_return'if full else 'via_offset')
        p=fresh
    return out,tags
