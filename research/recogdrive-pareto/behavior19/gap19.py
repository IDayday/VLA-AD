"""Supplementary experiment. Condition on a tracked gap, solve spatial and temporal boundary values."""
import planner19 as pl
from planner19 import *
from interactions19 import track_events,relation,TrackedObjectType
import test19 as run
def slots(x,r):
    tracks={}
    for t,frame in enumerate(x.c.observation.detections_tracks[:41]):
        for a in frame.tracked_objects.tracked_objects:
            if a.tracked_object_type!=TrackedObjectType.VEHICLE or not a.metadata.track_token:continue
            tracks.setdefault(a.metadata.track_token,[]).append((a.center.x,a.center.y,a.center.heading,a.box.length))
    out={}
    for token,q in tracks.items():
        if len(q)!=41:continue
        z=np.array(q);side=g.lanes.lookup(r.m,z[:,:2],False);k=int(side[0])
        if k not in (r.j,*r.adj) or not (side==k).all():continue
        coord=sh.line_locate_point(r.line,sh.points(z[:,:2]))
        th=r.curve(coord,1)
        if np.cos(np.arctan2(th[:,1],th[:,0])-z[:,2]).min()<=.90:continue
        if coord.min()<.25 or coord.max()>r.line.length-.25:continue
        s=coord[-1]-r.start;sp=(coord[-1]-coord[-6])*2.
        if s<-.5 or abs(s-4*x.speed)>25:continue
        if k==r.j and coord[0]-r.start<x.car.front_length+z[0,3]*.5:continue
        if k in out and abs(s-4*x.speed)>abs(out[k][0]-4*x.speed):continue
        out[k]=s,sp,z[-1,3]*.5
    return out
def directed(x,r):
    t=.5*np.arange(1,9);u=t/4;v0=x.speed*np.cos(r.phi);vd=x.speed*np.sin(r.phi)
    allp=[];tags=[]
    for k,(station,speed,half) in slots(x,r).items():
        for front in (True,False):
            to=[k] if k!=r.j else (list(r.adj) if front else [k])
            # Follow behind a moving car or move into a different gap. Observe the same actor at 4 s.
            for dest in to:
                d=(1 if front else -1)
                ends=station+d*(half+(x.car.rear_length if front else x.car.front_length)+np.array([2.,5.,9.,14.]))
                ends=ends[(ends>6)&(ends<r.limit-.85)&(ends>4*v0-23)&(ends<4*v0+19)]
                segments=[]
                for end in ends:
                    for v1 in (max(.4,end/2-v0),max(.3,speed+1.5*d),max(.3,.65*(end/2-v0)+.35*speed)):
                        # Cubic Hermite in the longitudinal direction. Shift progress earlier or later.
                        s=end*(3*u**2-2*u**3)+4*v0*u*(1-u)**2-4*v1*u*u*(1-u)
                        if np.diff(s,prepend=0.).min()<.01:continue
                        segments.append(s)
                if not segments:continue
                s=np.stack(segments)
                for onset,dur in ([(0.,3.)] if dest==r.j else [(0.,3.),(.6,3.25),(1.15,2.8),(0.,3.9)]):
                    target=0 if dest==r.j else np.interp(s,r.adj[dest].ts,r.adj[dest].dist)
                    start=r.d0*(1-planner.blend(t/2.8))+vd*2.8*planner.slope(t/2.8)
                    lat=np.broadcast_to(start+target*planner.blend((t-onset)/dur),s.shape)
                    allp.append(make(x,r,s,lat))
                    tags+=['gap_ahead' if front else 'gap_behind']*len(s)
    return (np.concatenate(allp),tags) if tags else (np.empty((0,8,3),'f'),[])
def interaction(i):
    q=pl.solve19(i)
    if not q['labels']:return q
    a=json.loads(gzip.decompress(report.read(HERE19/'hold3'/(str(i)+'.json.gz'))))
    x=scene(i);r=corridor(x);obstacles(x)
    lab=a['labels']+q['labels']
    plans=np.array([v['plan'] for v in lab],'f')
    z=sim(x.c,plans);ref=plan_dynamics(x,plans)
    tracks=track_events(x,r,z,ref)
    for l,e in zip(lab,tracks):e['mode']=l['mode']
    q['spatial_events']=relation(tracks[:len(a['labels'])])
    q['combined_events']=relation(tracks)
    q['outcomes']=tracks
    return q
if __name__=='__main__':
    pl.proposals=directed
    run.solve19=interaction
    run.run('hold','gap3',0,4)
