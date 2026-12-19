"""Track-specific ordering and counterfactual occupancy. No inference of driver intent from speed alone."""
from planner19 import *
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
import argparse
def centered(x,r,states):
    # Holding the longitudinal schedule fixed, remove only the lateral maneuver.
    points=sh.points(states[:,:,:2])
    ss=sh.line_locate_point(r.line,points)
    s=ss.clip(r.start,r.start+r.limit)
    u=r.curve(s,1);theta=np.arctan2(u[:,:,1],u[:,:,0])
    t=np.arange(41)*.1;phi=1-planner.blend(t/2.)
    d=r.d0*phi+2*x.speed*np.sin(r.phi)*planner.slope(t/2.)
    q=states.copy()
    q[:,:,:2]=r.curve(s)+d[None,:,None]*np.stack([-np.sin(theta),np.cos(theta)],-1)
    q[:,:,2]=theta+phi*r.phi;q[:,0,:]=states[:,0,:]
    conflict=[set() for _ in q];sweeps=body_sweeps(x.c,q)
    for j in range(5,40):
        tree=x.objects[j]
        if len(tree):
            who,obj=tree.query(sweeps[:,j],predicate='intersects')
            for l,k in zip(who,obj):conflict[l].add(x.actors[j][k])
    return conflict,ss
def track_events(x,r,z,p):
    conflict,sz=centered(x,r,z);other,sp=centered(x,r,p)
    result=[dict(blocks=sorted(a&b),pass_lead=[],pass_parked=[],behind_lead=[],front_gap=[],rear_gap=[])for a,b in zip(conflict,other)]
    actors={}
    for j,frame in enumerate(x.c.observation.detections_tracks[:41]):
        for a in frame.tracked_objects.tracked_objects:
            if a.tracked_object_type!=TrackedObjectType.VEHICLE or not a.metadata.track_token:continue
            pos=a.center
            if np.linalg.norm([pos.x-x.o[0],pos.y-x.o[1]])>105:continue
            actors.setdefault(a.metadata.track_token,[]).append([j,pos.x,pos.y,pos.heading,a.box.length,a.box.width])
    for token,records in actors.items():
        if len(records)!=41:continue
        track=np.array(records)
        q=sh.points(track[:,1:3]);lane=g.lanes.lookup(r.m,track[:,1:3],False)
        sid=int(lane[0])
        if sid not in [r.j,*r.adj] or not (lane==sid).all():continue
        sta=sh.line_locate_point(r.line,q)
        direct=r.curve(sta,1);theta=np.arctan2(direct[:,1],direct[:,0])
        if (np.cos(track[:,3]-theta)<.90).any() or sta.min()<.25 or sta.max()>r.line.length-.25:continue
        ends=r.m.inner[sid]
        dist=track[:,4]*.5
        front=((np.minimum(sz,sp)-sta)>dist+x.car.rear_length)
        behind=((sta-np.maximum(sz,sp))>dist+x.car.front_length)
        for h in range(len(z)):
            if sid==r.j and behind[h,:4].all():
                if front[h,-4:].all():
                    kind='pass_lead' if sta[-1]-sta[0]>4 else 'pass_parked'
                    result[h][kind].append(token)
                elif behind[h,-4:].all() and sta[-1]-min(sz[h,-1],sp[h,-1])<35 and sh.contains(ends,sh.Point(z[h,-1,:2])):
                    result[h]['behind_lead'].append(token)
            if sid!=r.j and sh.contains(ends,sh.Point(z[h,-1,:2])) and sh.contains(ends,sh.Point(p[h,-1,:2])):
                if abs(sta[-1]-sz[h,-1])>35:continue
                if front[h,-4:].all():result[h]['front_gap'].append(token)
                if behind[h,-4:].all():result[h]['rear_gap'].append(token)
    return result
def relation(q):
    A=lambda k:{u for a in q for u in a[k]}
    return dict(same_car_follow_or_pass=bool(A('behind_lead')&(A('pass_lead')|A('pass_parked'))),
        same_car_merge_ahead_or_behind=bool(A('front_gap')&A('rear_gap')),
        stationary_pass=bool(A('pass_parked')),moving_pass=bool(A('pass_lead')),
        center_conflict=any(u['blocks'] and u['mode']!='stay' for u in q),
        return_avoids=any(u['blocks']and (u['mode'].startswith('return')or u['mode'].startswith('offset')) for u in q),
        change_avoids=any(u['blocks']and u['mode'].startswith('change')for u in q))
def analyze(a):
    i=a['row'];x=scene(i);r=corridor(x);obstacles(x)
    orig=load_old(i);allobs=orig+a['labels']
    plans=np.asarray([l['plan']for l in allobs],'f')
    z=sim(x.c,plans);pl=plan_dynamics(x,plans)
    evidence=track_events(x,r,z,pl);logs=[]
    for h,(item,y,yp,ev) in enumerate(zip(allobs,z,pl,evidence)):
        sig=signature(r,y)
        if sig is None or sig!=signature(r,yp):
            assert h<len(orig)
            continue
        mode=family(sig,r)
        if h>=len(orig):assert mode==item['mode'].replace('offset_touch','offset')
        logs.append(dict(mode=mode,old=h<len(orig),idx=h if h<len(orig)else h-len(orig),**ev))
    return dict(row=i,before=relation([u for u in logs if u['old']]),combined=relation(logs),labels=logs)
def main():
    folder=HERE19/sys.argv[1];n=int(sys.argv[2]);dst=HERE19/(sys.argv[1]+'_actors.jsonl')
    done=set()
    if dst.exists():done={json.loads(s)['row']for s in open(dst)}
    load19()
    start=time.monotonic()
    with mp.get_context('fork').Pool(3,initializer=init) as pool, dst.open('a') as out:
        while len(done)<n and time.monotonic()-start<3600:
            jobs=[]
            for f in folder.glob('*.json.gz'):
                if int(f.name.split('.')[0])in done:continue
                a=json.loads(gzip.decompress(report.read(f)))
                if not any(l['mode']!='stay'for l in a['labels']):
                    out.write(json.dumps(dict(row=a['row'],skipped=True))+'\n');done.add(a['row'])
                else:jobs.append(a)
            for row in pool.imap_unordered(analyze,jobs):
                out.write(json.dumps(row)+'\n');done.add(row['row'])
            out.flush()
            print(time.ctime(),len(done),flush=True)
            if len(done)<n:time.sleep(10)
if __name__=='__main__':main()
