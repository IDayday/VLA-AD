"""Blind continuous-box classifier, with no reads of true geometry, actuations or target labels."""

from time import perf_counter,process_time
from pathlib import Path

import numpy as np

from motion_dynamic_cert_io import OUT,PROTOCOL,TIMES,TEACHERS,arrays,digest,load,read,write

GAPS=np.arange(.25,100,.5)
L_EDGES=np.arange(1.,15.1,1.)
W_EDGES=np.arange(.5,4.55,.5)
A_EDGES=np.arange(-1.5,1.51,.5)
EPS=1.e-9
SHAPE=(len(L_EDGES)-1,len(W_EDGES)-1,len(GAPS))
GEOMETRIES=int(np.prod(SHAPE))


def motion_bounds(v):
    """Integrated rectified velocity. The singleton zero hypothesis is followed by six continuous acceleration boxes."""
    low=np.r_[0.,A_EDGES[:-1]]; high=np.r_[0.,A_EDGES[1:]]
    def travel(a):
        aa=a[:,None]
        t=TIMES[None,:]
        # Integral for a vehicle stopped before t is v²/(-2a), continuous at its stopping time.
        move=v*t+aa*t*t/2
        stopping=np.full_like(aa,np.inf)
        np.divide(-v*v,2*aa,out=stopping,where=aa<0)
        return np.where(v+aa*t>=0,move,stopping)
    lo,hi=travel(low),travel(high)
    if np.any(lo>hi+EPS):raise ValueError("Displacement support reversed")
    return (lo+hi)/2,.25+(hi-lo)/2


def longitudinal_projection(path,lengths,widths,tol):
    """Horizontal obstacle-centre slab prior to any uncertain displacement."""
    x,y,yaw=path.T
    c,s=np.cos(yaw),np.sin(yaw)
    one,zero=np.ones_like(x),np.zeros_like(x)
    ax=np.stack((one,zero,c,-s),axis=1);ay=np.stack((zero,one,s,c),axis=1)
    ego=1.5*np.abs(ax*c[:,None]+ay*s[:,None])+.8*np.abs(-ax*s[:,None]+ay*c[:,None])
    extent=ego[:,:,None]+np.abs(ax[:,:,None])*lengths+np.abs(ay[:,:,None])*widths+tol
    offset=(x[:,None]*ax+y[:,None]*ay)[:,:,None]
    coeff=ax[:,:,None];nonzero=coeff!=0
    a=np.divide(offset-extent,coeff,out=np.zeros_like(extent),where=nonzero)
    b=np.divide(offset+extent,coeff,out=np.zeros_like(extent),where=nonzero)
    lo=np.max(np.where(nonzero,np.minimum(a,b),-np.inf),axis=1)
    hi=np.min(np.where(nonzero,np.maximum(a,b),np.inf),axis=1)
    independent=np.all(nonzero|(np.abs(offset)<=extent),axis=1)
    return lo,hi,independent


def sampler(low,high,valid):
    """Union of per-time centre-gap intervals per (acceleration box, size box)."""
    ai,ti,size=np.nonzero(valid&(low<=high))
    left=np.searchsorted(GAPS,low[ai,ti,size],side="left")
    right=np.searchsorted(GAPS,high[ai,ti,size],side="right")
    changes=np.zeros((low.shape[0],low.shape[2],len(GAPS)+1),dtype=np.int16)
    np.add.at(changes,(ai,size,left),1);np.add.at(changes,(ai,size,right),-1)
    return np.cumsum(changes[:,:,:-1],axis=2)>0


def classes(paths,speeds):
    llo,wlo=(v.ravel() for v in np.meshgrid(L_EDGES[:-1]/2,W_EDGES[:-1]/2,indexing="ij"))
    lhi,whi=(v.ravel() for v in np.meshgrid(L_EDGES[1:]/2,W_EDGES[1:]/2,indexing="ij"))
    shifts=[motion_bounds(v) for v in speeds]
    store=np.empty((2,len(paths),len(A_EDGES),GEOMETRIES),dtype=np.int8)
    # Widening a rectangle longitudinally by h increases every moving SAT-axis g interval
    # by exactly h at both ends. Axes perpendicular to longitudinal displacement are unchanged.
    for k,path in enumerate(paths):
        outer_lo,outer_hi,outer_ok=longitudinal_projection(path,lhi,whi,EPS)
        inner_lo,inner_hi,inner_ok=longitudinal_projection(path,llo,wlo,-EPS)
        for w,(dm,h) in enumerate(shifts):
            dm=dm[:,:,None];h=h[:,:,None]
            outer=sampler(outer_lo[None]-dm-h,outer_hi[None]-dm+h,outer_ok[None])
            inner=sampler(inner_lo[None]-dm+h,inner_hi[None]-dm-h,inner_ok[None]&(llo[None,None,:]>=h))
            if np.any(inner&~outer):raise ValueError("Inner intersects while outer is disjoint")
            store[w,k]=np.where(inner,1,np.where(outer,0,-1)).reshape(len(A_EDGES),-1)
    return store


def own_masks(state,observed):
    return ~np.any((state[:,:2]==-observed[:,:,None,None]),axis=1)


def feasible(own,mode):
    if mode in ("A_constant","B_shared_a"):
        common=np.all(own,axis=0)
        return np.broadcast_to(common,own.shape)
    if mode=="C_independent_a":
        # Cartesian products by shared geometry; no acceleration agreement required.
        return own & np.all(np.any(own,axis=1),axis=0)[None,None,:]
    if mode=="D_separate":return own
    raise ValueError(mode)


def choose_model(state,mode):
    return state[:,:,0:1] if mode=="A_constant" else state[:,:,1:]


def certify(state,alive):
    pred=np.zeros(state.shape[:2],dtype=np.int8)
    for w in range(2):
        a=alive[w].ravel()
        if a.any():
            vals=state[w].reshape(state.shape[1],-1)[:,a]
            pred[w,np.all(vals<0,axis=1)]=-1
            pred[w,np.all(vals>0,axis=1)]=1
    return pred


def cache_path(ident):
    return OUT/"blind-states"/(str(ident)+".npz")


def cache_state(ident,state):
    path=cache_path(ident);path.parent.mkdir(parents=True,exist_ok=True)
    arrays(path,safe=np.packbits(state<0,axis=3),hit=np.packbits(state>0,axis=3))


def read_state(ident):
    d=load(cache_path(ident))
    a=np.unpackbits(d["hit"],axis=3,count=GEOMETRIES).astype(np.int8)
    return a-np.unpackbits(d["safe"],axis=3,count=GEOMETRIES).astype(np.int8)


def blind():
    if (OUT/"blind-lock.json").exists():raise ValueError("Blind predictions already frozen")
    public=load(OUT/"public-paths.npz");source=load(OUT/"dynamics-probes.npz")
    if set(public)!={"id","group","fold","paths","speeds","actions"} or set(source)!={"id","regimes","contact"}:
        raise ValueError("Unexpected field in blind interface")
    assert np.array_equal(public["id"],source["id"])
    n=len(public["id"]);pred=np.zeros((n,3,4,2,28),np.int8);counts=np.zeros((n,3,4,2),int)
    timing=np.zeros((n,2,2));state_hashes={}
    for i,(ident,paths,speeds) in enumerate(zip(public["id"],public["paths"],public["speeds"],strict=True)):
        wall=perf_counter();cpu=process_time()
        state=classes(paths,speeds)
        timing[i,0]=perf_counter()-wall,process_time()-cpu
        cache_state(ident,state);state_hashes[str(ident)]=digest(cache_path(ident))
        wall=perf_counter();cpu=process_time()
        for r,labels in enumerate(source["contact"][i]):
            for j,mode in enumerate(TEACHERS):
                sub=choose_model(state,mode)
                survivors=feasible(own_masks(sub,labels),mode)
                counts[i,r,j]=survivors.sum((1,2))
                pred[i,r,j]=certify(sub,survivors)
        timing[i,1]=perf_counter()-wall,process_time()-cpu
        if (i+1)%9==0:print("blind",i+1,n,flush=True)
    path=OUT/"blind-predictions.npz"
    arrays(path,id=public["id"],actions=public["actions"],regimes=source["regimes"],teachers=np.asarray(TEACHERS),
           prediction=pred,world_compatible_boxes=counts)
    code_files=[Path(__file__),Path(__file__).with_name("motion_dynamic_cert_io.py")]
    write(OUT/"blind-lock.json",{"protocol_sha256":digest(PROTOCOL),"teacher_files":{p.name:digest(p) for p in code_files},
         "allowed_source_sha256":{k:digest(OUT/k) for k in ("public-paths.npz","dynamics-probes.npz")},
         "predictions_sha256":digest(path),"state_hashes":state_hashes,"cases":n,"geometry_boxes":GEOMETRIES,
         "acceleration_boxes":len(A_EDGES)-1,"model_input":"trajectory + known initial speed + four observed probes, no target outcome",
         "timing_wall_cpu_s":{"blind_geometry":timing[:,0].sum(0).tolist(),"initial_certificate":timing[:,1].sum(0).tolist()}})


if __name__=="__main__":blind()
