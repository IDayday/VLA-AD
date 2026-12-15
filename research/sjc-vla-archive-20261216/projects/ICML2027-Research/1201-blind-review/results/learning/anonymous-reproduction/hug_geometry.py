"""Conservative four-axis overlap envelopes for the registered exogenous traffic programs.

This module receives ego paths and relative longitudinal displacements. Absolute
focal actor poses and dimensions are intentionally absent from its interface.
"""
import numpy as np

GAP_EDGES=np.arange(0.,100.01,.5)
LENGTH_EDGES=np.arange(1.,15.01,1.)
WIDTH_EDGES=np.arange(.5,4.51,.5)
TOLERANCE=.001


def swept_cells(path,travel,half_lengths,half_widths,tolerance):
    x,y,yaw=path.T
    c,s=np.cos(yaw),np.sin(yaw)
    ux=np.column_stack((np.ones_like(c),np.zeros_like(c),c,-s))
    uy=np.column_stack((np.zeros_like(c),np.ones_like(c),s,c))
    offset=((travel-x)[:,None]*ux-y[:,None]*uy)[:,:,None]
    radius_ego=1.5*abs(ux*c[:,None]+uy*s[:,None])+.8*abs(-ux*s[:,None]+uy*c[:,None])
    radius=radius_ego[:,:,None]+abs(ux)[:,:,None]*half_lengths+abs(uy)[:,:,None]*half_widths+tolerance
    a=ux[:,:,None]
    nonzero=a!=0
    lo=np.divide(-radius-offset,a,out=np.zeros_like(radius),where=nonzero)
    hi=np.divide(radius-offset,a,out=np.zeros_like(radius),where=nonzero)
    lower=np.where(nonzero,np.minimum(lo,hi),-np.inf).max(axis=1)
    upper=np.where(nonzero,np.maximum(lo,hi),np.inf).min(axis=1)
    valid=(lower<=upper)&~((~nonzero)&(abs(offset)>radius)).any(axis=1)
    centers=(GAP_EDGES[:-1]+GAP_EDGES[1:])/2
    indices=np.broadcast_to(np.arange(len(half_lengths)),lower.shape)[valid]
    prefix=np.zeros((len(half_lengths),len(centers)+1),dtype=np.int16)
    np.add.at(prefix,(indices,np.searchsorted(centers,lower[valid],side="left")),1)
    np.add.at(prefix,(indices,np.searchsorted(centers,upper[valid],side="right")),-1)
    return np.cumsum(prefix[:,:-1],axis=1)>0


def geometry_states(paths,displacements):
    p=np.asarray(paths,dtype=float)
    d=np.asarray(displacements,dtype=float)
    if p.ndim!=3 or p.shape[2]!=3 or d.shape[1]!=p.shape[1] or np.max(abs(p[:,0]))>1e-8 or np.any(d[:,0]!=0):
        raise ValueError("Expected aligned time-zero relative paths and world displacements")
    guard=(GAP_EDGES[1]-GAP_EDGES[0])/2
    inner=np.meshgrid(LENGTH_EDGES[:-1]/2-guard,WIDTH_EDGES[:-1]/2,indexing="ij")
    outer=np.meshgrid(LENGTH_EDGES[1:]/2+guard,WIDTH_EDGES[1:]/2,indexing="ij")
    pairs=[]
    for travel in d[:,1:]:
        row=[]
        for path in p[:,1:]:
            inside=swept_cells(path,travel,inner[0].ravel(),inner[1].ravel(),-TOLERANCE)
            possible=swept_cells(path,travel,outer[0].ravel(),outer[1].ravel(),TOLERANCE)
            if (inside & ~possible).any():
                raise ValueError("Inner contact envelope escaped outer envelope")
            row.append(np.where(inside,1,np.where(possible,0,-1)).ravel())
        pairs.append(row)
    return np.asarray(pairs,dtype=np.int8)


def route_guard(paths,route):
    goal=(np.arange(len(route))+1)/(.9*len(route))>=1
    if not goal.any() or goal.all():
        return np.zeros(len(paths),bool),np.zeros(len(paths))
    dist=np.linalg.norm(paths[:,1:,:2,None]-np.asarray(route).T,axis=2)
    margin=(dist[:,:,goal].min(axis=2)-dist[:,:,~goal].min(axis=2)).min(axis=1)
    return margin>1e-6,margin


def actual_box_geometry(paths,actors):
    """Fast exact-timed, full-box foreground baseline with the four SAT axes."""
    t=np.asarray(paths,dtype=float)
    b=np.asarray(actors,dtype=float)
    yaw=t[:,None,:,2]
    angle=b[None,:,:,6]-yaw
    delta=b[None,:,:,:2]-t[:,None,:,:2]
    c,s=np.cos(yaw),np.sin(yaw)
    x=delta[...,0]*c+delta[...,1]*s
    y=-delta[...,0]*s+delta[...,1]*c
    c,s=np.cos(angle),np.sin(angle)
    length=b[None,:,:,4]*.5
    width=b[None,:,:,3]*.5
    margin=np.maximum.reduce((abs(x)-1.5-length*abs(c)-width*abs(s),
                              abs(y)-.8-length*abs(s)-width*abs(c),
                              abs(x*c+y*s)-length-1.5*abs(c)-.8*abs(s),
                              abs(-x*s+y*c)-width-1.5*abs(s)-.8*abs(c)))
    return (margin<=0).transpose(1,0,2),margin.transpose(1,0,2)
