"""Behavior-conditioned terminal and via-point planning on an initial lane group."""
from context19 import *
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
import propose
import planner
from collections import Counter
from itertools import groupby

def corridor(x):
    m,j,_=start_map(x.c);allowed=set(map(int,x.c.route_lane_ids))
    if not 0<=j<m.regular or int(m.info[j,0])not in allowed or int(m.info[j,0]) not in m.line:return
    key=int(m.info[j,0]);line=m.line[key]
    a=sh.line_locate_point(line,sh.Point(x.o[:2]));limit=line.length-a
    if limit<4:return
    ts=np.linspace(max(0,a-5),min(a+110,line.length),max(12,int(min(115,limit+5)*5)))
    pts=sh.get_coordinates(sh.line_interpolate_point(line,ts))
    curve=CubicSpline(ts,gaussian_filter1d(pts,1.35,axis=0,mode='nearest'),axis=0)
    u=curve(a,1);h=np.arctan2(u[1],u[0]);phi=wrap(x.o[2]-h)
    if abs(phi)>.55:return
    d0=(x.o[:2]-curve(a))@np.array([-np.sin(h),np.cos(h)])
    adj={}
    for k in sorted(m.neighbors[j]):
        target=int(m.info[k,0])
        if target not in allowed or target not in m.line:continue
        fids=set(m.info[j,3:5])&set(m.info[k,3:5])-{0,-1}
        if len(fids)!=1:continue
        fid=int(next(iter(fids)))
        if fid not in m.widx:continue
        wall=m.boundary.geometries[m.widx[fid]]
        other=m.line[target]
        stations=np.linspace(a,min(a+95,line.length),40)
        xy=curve(stations);der=curve(stations,1);hv=np.arctan2(der[:,1],der[:,0])
        p=sh.line_locate_point(other,sh.points(xy))
        compare=sh.get_coordinates(sh.line_interpolate_point(other,p))
        side=(compare-xy)*np.stack([-np.sin(hv),np.cos(hv)],1)
        ds=side.sum(1);sign=int(np.sign(np.median(ds)))
        if not sign or np.median(abs(ds))>5.6 or np.median(abs(ds))<2.2 or (p[-1]-p[0])<3.:continue
        inside=sh.get_coordinates(sh.line_interpolate_point(wall,sh.line_locate_point(wall,sh.points(xy))))
        sep=np.linalg.norm(inside-xy,axis=1)
        adj[k]=NS(id=target,wall=wall,fid=fid,idx=m.widx[fid],side=sign,ts=stations-a,dist=ds,sep=sep)
    return NS(m=m,j=j,key=key,adj=adj,limit=limit,curve=curve,start=a,phi=phi,d0=d0,allowed=allowed,line=line)
def clocks(x,r):
    v0=max(.0,x.speed*np.cos(r.phi));t=np.arange(1,9)*.5
    # Near-constant acceleration with short ramps. Every endpoint is a specific station in the lane.
    ds=np.minimum(r.limit-1.,np.r_[4*v0+np.array([0.,-4.,4.,-9.,9.,-15.,14.]),min(4*v0+3,r.limit-1.5)])
    ds=np.unique(np.round(ds[(ds>=5)&(ds>=max(5,1.82*v0))],2))
    q=v0*t+(ds[:,None]-4*v0)*(t/4)**2
    return q[(np.diff(q,axis=1,prepend=0.)>=-.001).all(1)]
def make(x,r,s,lat):
    xy=r.curve(s+r.start);u=r.curve(s+r.start,1);h=np.arctan2(u[...,1],u[...,0])
    plan=xy+np.stack([-np.sin(h),np.cos(h)],-1)*lat[...,None]
    return propose.pose((plan-x.o[:2])@propose.frame(x),wrap(h-x.o[2]))
def proposals(x,r):
    t=np.arange(1,9)*.5;s=clocks(x,r)
    if not len(s):return np.zeros((0,8,3),'f'),[]
    q=[];src=[]
    v=x.speed*np.sin(r.phi)
    natural=r.d0*(1-planner.blend(t/3))+3*v*planner.slope(t/3)
    def add(tag,d):
        q.append(np.broadcast_to(d,s.shape));src.extend([tag]*len(s))
    add('stay',natural)
    for side in [-1,1]:
        for amp in [.95,1.17]:
            add('offset',natural+side*amp*np.sin(np.pi*t/4.)**2)
    for k,a in r.adj.items():
        w=np.interp(s,a.ts,a.dist);side=a.side
        for end in [2.7,3.35,4.0]:
            for delta in [0.,-.44]:
                d=planner.blend(t/end)
                add('switch',(w+delta*side)*d+r.d0*(1-d)+end*v*planner.slope(t/end))
        # A via-point beyond the shared boundary, then a centered landing in the source lane.
        half=np.interp(s,a.ts,a.sep)
        for extra in [.76,1.04,1.34]:
            for amp in [np.sin(np.pi*t/4)**2,4*(t/4)*(1-t/4)*np.sin(np.pi*t/4)]:
                add('excursion',natural+(side*(half+extra)-r.d0*.2)*amp)
        # Execute a return early enough for the tracking controller to settle.
        # Nearly triangular lateral velocity, zero slopes at phase boundaries.
        for horizon in (3.05,3.4,3.65):
            u=(t/horizon).clip(0,1)
            b0=2*np.minimum(u,1-u)
            profile=np.where(b0<.5,2*b0*b0,1-2*(1-b0)**2)
            for extra in (.86,1.19):
                via=side*(np.interp(s[:,2],a.ts,a.sep)[:,None]+extra)
                lat=natural+(via-natural)*profile-side*.25*planner.blend(2*u-1)
                add('return_lead',lat)
        for duration in (3.45,3.75):
            u=(t/duration).clip(0,1)
            for extra in (.97,1.34):
                via=side*(np.interp(s[:,2],a.ts,a.sep)[:,None]+extra)
                lat=natural+(via-natural)*np.sin(np.pi*u)**2-side*.40*planner.blend(2*u-1)
                add('return_sine',lat)
    for side in (-1,1):
        for duration in (2.75,3.15,3.5):
            u=(t/duration).clip(0,1)
            for amp in (1.11,1.28,1.43):
                add('offset_lead',natural+(side*amp-natural)*np.sin(np.pi*u)**2-side*.08*planner.blend(2*u-1))
    from via19 import solve_via
    p=make(x,r,np.tile(s,(len(q),1)),np.vstack(q))
    extra,et=solve_via(x,r,s,make)
    if extra:p=np.concatenate([p,extra]);src.extend(et)
    return p,src

def signature(r,z,strict_end=True):
    # Only the initial road group. Require explicit core occupancy, not end-point drift.
    m=r.m;j=r.j;pos=sh.points(z[:,:2])
    lanes=g.lanes.lookup(m,z[:,:2],False)
    if lanes[0]!=j:return
    runs=[int(k)for k,_ in groupby(lanes)]
    if len(runs)==1:
        d=sh.distance(r.line,pos)
        if d[0]<=.35 and max(d[-6:])<=.35 and max(d[5:-6])>=.9:return ('offset',j)
        if max(d[20:])<=.65:return ('stay',j)
        return
    if len(runs)>3 or runs[1]not in r.adj or (len(runs)==3 and runs[2]!=j):return
    k=runs[1];a=r.adj[k]
    inside=sh.contains(m.inner[k],pos)
    if not sh.contains(m.inner[j],pos[0]):return
    if len(runs)==2:
        if not inside[-6:].all():return
        return ('change',k)
    if not sh.contains(m.inner[j],pos[-6:]).all():return
    if not any(len(list(group))>=6 for val,group in groupby(inside) if val):return
    return ('return',k)

def validate(x,r,ctx,z,sig):
    # For crossings only, uniquely assigned regular lane polygons, no junctions or other walls.
    name,k=sig;m=r.m;j=r.j
    keys=[r.key] if k==j else [r.key,r.adj[k].id]
    if ctx.starts is not None and r.key not in ctx.starts:return 'history'
    if ctx.initial:return 'initial'
    rr,cc=contacts(m,x,z[None])
    if k==j:
        if len(rr):
            if name!='offset' or len(set(cc))!=1 or rr.max()==39:return 'touch'
            if not any(a.idx==int(cc[0]) for a in r.adj.values()):return 'touch'
            if rr.max()-rr.min()+1!=len(set(rr)):return 'touch'
            if sh.intersects(sh.LineString(z[:,:2]),m.boundary.geometries[cc[0]]):return 'touch'
        return ''
    adj=r.adj[k];wall=adj.wall
    if m.btypes.get(adj.fid)!=0:return "not_divider"
    if set(cc)!={adj.idx}:return 'extra_wall'
    line=sh.LineString(z[:,:2]);hit=sh.intersection(line,wall)
    n=1 if name=='change'else 2
    if len(sh.get_parts(hit))!=n or any(h.geom_type!='Point' for h in sh.get_parts(hit)):return 'cross_count'
    if rr.max()==39:return 'unsettled'
    if any(min(d,wall.length-d)<1.5 for d in sh.line_locate_point(wall,sh.get_parts(hit))):return 'near_end'
    # Check both lane limits after the first actual departure. Initial prefix is exempt.
    lanes=g.lanes.lookup(m,z[:,:2],False)
    t0=np.where(lanes==k)[0][0]
    limits=hp.map_edges(m.name)[0]
    for key in keys:
        ids=(lanes==m.ids[key])&(np.arange(len(z))>=t0)
        if not ids.any():continue
        limit=limits.get(key,np.nan)
        if not np.isfinite(limit):
            pr=ctx.priors.get(str(key))
            if not pr or pr['distance']>3.25:return 'unknown_speed'
            limit=pr['cap']
        if max(z[ids,3])>limit+.25:return 'speed'
    return ''
def family(sig,r):
    if sig is None:return ''
    name,k=sig
    return name if k==r.j else name+('_left' if r.adj[k].side>0 else '_right')
def solve19(i):
    x=scene(i);r=corridor(x)
    if r is None:return dict(row=i,token=x.r['token'],log=x.r['log'],outside=True,labels=[],before=[])
    x.official(original(x));obstacles(x);ctx=reasons(x)
    p,t=proposals(x,r);n=len(p)
    oldbank=load_old(i)
    before=[];previous=[];why=Counter()
    if oldbank:
        po=np.array([a['plan']for a in oldbank],'f');zo=sim(x.c,po);lo=plan_dynamics(x,po)
        for j,a in enumerate(oldbank):
            sa=signature(r,zo[j]);sb=signature(r,lo[j])
            if sa is not None and sa==sb:
                before.append(family(sa,r))
    stats=dict(row=i,token=x.r['token'],log=x.r['log'],city=r.m.name,speed=float(x.speed),adj=len(r.adj),before=before,labels=[],why=why,n=n)
    if not n:return stats
    ok=valid(x,p);why['invalid']+=int((~ok).sum());t=np.asarray(t)[ok];p=p[ok]
    if not len(p):return stats
    z,raw,met=x.batch(p);pl=plan_dynamics(x,p);mask,_,gap=screen(x,p,z,raw)
    good=np.where(mask==0)[0]
    for b0,nam in zip([1,2,4,8,16,32],['safety','ttc','kin','tracking','road','gap']):why[nam]+=int(((mask&b0)!=0).sum())
    if not len(good):return stats
    ea=evaluate_rules(x.c,z[good]);eb=evaluate_rules(x.c,pl[good])
    for l,j in enumerate(good):
        sig=signature(r,z[j]);mode=family(sig,r)
        if sig is None or sig!=signature(r,pl[j]):
            why[t[j]+'_miss']+=1;continue
        if any(vv[q][l]for vv in (ea,eb) for q in ('offroute','overspeed','rear_risk')):
            why['traffic']+=1;continue
        err=validate(x,r,ctx,z[j],sig)or validate(x,r,ctx,pl[j],sig)
        if err:why[err]+=1;continue
        key=sig[1];a=r.adj.get(key)
        if sig[0]=='offset':
            ids=set(contacts(r.m,x,z[j:j+1])[1])|set(contacts(r.m,x,pl[j:j+1])[1])
            if len(ids)>1:why['mismatch_wall']+=1;continue
            if ids:
                a=next(aa for aa in r.adj.values()if aa.idx in ids)
                mode='offset_touch'
        if a and r.m.btypes.get(a.fid)!=0:why['not_divider']+=1;continue
        label=dict(mode=mode,grade='conditional'if a else 'strict',src=str(t[j]),plan=p[j].tolist(),raw=raw[j].tolist(),met=met[j].tolist(),
          s4=float(np.linalg.norm(np.diff(z[j,:,:2],axis=0),axis=1).sum()),gap=float(gap[j].min()),lane=r.key,
          other=a.id if a else None,wall=a.fid if a else None,btype=r.m.btypes.get(a.fid)if a else None,
          gt_same=bool(a and a.idx in ctx.jump and ctx.jump[a.idx]==(r.key,a.id)),idx=int(j))
        stats['labels'].append(label)
    if stats['labels']:
        checks=[v['idx']for v in stats['labels']]
        if all(l['src'].isdigit() for l in stats['labels']):
            witnesses={}
            for l in stats['labels']:witnesses.setdefault((l['src'],l['mode']),l['idx'])
            checks=list(witnesses.values())
        stats['err']=independent(x,dict(plan=p,z=z,met=met),checks)
    return stats
