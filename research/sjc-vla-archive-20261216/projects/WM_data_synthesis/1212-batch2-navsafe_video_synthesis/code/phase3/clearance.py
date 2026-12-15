"""Targeted side clearances. Keep an escape manoeuvre only if an unobstructed return exists."""
from planner import *
from native import NativeVerifier
from geometry import Scene,LABEL_TIME
from proposals import check_history
from generate import history_views,cues
from templates import static,VEHICLES
from extension_events import PROPS
from inventory import stats
from collections import defaultdict
from bisect import insort
from deficit_windows import nearest
from itertools import islice
import random,geometry

def layouts(h,record,code):
    if h.lane is None or h.speed<4.5 or h.speed>11.8 or h.arc[-1]<25:return
    seed=int(record['token'][:9],16)
    d=float(np.clip(h.speed*(2.8+.15*(seed%5)),14.,29.))
    if d>h.arc[-1]-9:return
    for side in ((1,-1) if seed%2 else (-1,1)):
        if code=='I-3':
            asset,size=VEHICLES[seed%3]
            r=size[1]/2
        elif code=='I-2':
            asset='cone';size=None;r=.22
        else:
            asset=list(PROPS)[seed%len(PROPS)]
            size=PROPS[asset][0];r=size[1]/2
        y=side*(1.149+r+(.10,.22,.0,-.14)[(seed//3)%4])
        p,a=h.at(d,y)
        obj=static('roadside',asset,p,a,size)
        if asset in PROPS:obj.update(category='generic_object',size=size)
        if code=='I-3':obj.update(appearance_action='parked at the edge of the roadway, partially protruding into the lane')
        actors=[obj]
        if code=='I-2':
            p2,a2=h.at(d+2.35,y+side*.69)
            actors.append(static('works','barrier',p2,a2))
        yield dict(record,sample_id=f"{code}-{record['token']}clear"+('L' if side>0 else 'R'),
                   stage3_source='edge_edit',actors=actors,event=dict(kind=code,distance=d,side=side,offset_m=y,
                   speed_limit=h.limit,choice='open',clear_after_s=6.4,road_feature='partial_edge_obstruction'),
                   original_poses_local=h.poses.tolist(),pose_time_s=LABEL_TIME.tolist())

def assess(h,r,native):
    road,actors,traffic=env=scenario(h,r)
    raw=h.scene.original(T)
    gap=min(float(shapely.distance(ego_boxes(raw),b).min()) for b,m in actors)
    if gap>.44:return None,'already_clear'
    line,L=fit_route(h);control=signals(h,r)
    side=-r['event']['side'];d=r['event']['distance']
    spaces=[(v,None) for v in (.42,.55,.7,.85)]
    for v,b,a,key in adjacent(h):
        if side*v>0:spaces.extend([(delta,(v,b,a,key)) for delta in (1.,1.25,1.55)])
    options=[]
    for factor in (1.,.88,.74):
        speeds=h.speed*(1-(1-factor)*ease(T/2.1))
        dist=speed_positions(speeds)
        if dist[-1]>L+.06 or dist[-1]<d+8:continue
        for amp,lanes in spaces:
            start=float(np.interp(d-6.7,dist,T))
            tail=float(np.interp(d+4.1,dist,T))
            travel=max(1.65,2.*amp**.45)
            begin=max(0.,start-travel)
            if tail+travel>6.38:continue
            shift=side*amp*(ease((T-begin)/travel)-ease((T-tail)/travel))
            p=follow_route(line,dist,shift)
            prop=check_kinematics(p,h)
            if not prop:continue
            info=dict(offset_m=side*amp,start_s=begin,rejoined=True)
            if lanes:
                delta,base,other,border=lanes
                info.update(shared_boundary=border,start_lane=base.key,target_lane=other.key,
                            lane_group=base.group,boundary_type=0)
            err,clearance=replay(h,r,env,control,p,info)
            if err or clearance<.55:continue
            utility=prop['progress_m']/L*8.-.45*prop['rms_accel_mps2']-.38*amp+min(.92,clearance)
            options.append((utility,p,prop,info,clearance))
    if not options:return None,'no_return_corridor'
    if not check_history(h,r['actors']):return None,'prior_conflict'
    vis=cues(h.scene,history_views(h.scene),r['actors'])
    if min(vis.sum(1))<2:return None,'not_visible'
    ref,score=native.context(r)
    valid=[]
    for val,p,prop,info,clearance in sorted(options,key=lambda item:-item[0])[:5]:
        m=score(p[::2])
        if not all(m.get(k)==1. for k in HARD):continue
        dist,vend,turn=summarize(p)
        value=val+1.5*m['pdm_score']
        tex=dict(prop,name='edge_clearance_return',family='return',maneuver=info,min_edit_margin_m=clearance,
                 end_mps=vend,turn_deg=turn,native_metrics=m,ordering_value=value)
        valid.append((value,dict(r,poses_local=p[::2].tolist(),selected=tex,exposure_mask=vis.tolist(),
                                 original_min_edit_gap_m=gap)))
        if m['lane_keeping']==1.:break
    if not valid:return None,'native_reject'
    return max(valid,key=lambda x:x[0])[1],None

def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('code');p.add_argument('--goal',type=int,default=125)
    p.add_argument('--start',type=int,default=360);p.add_argument('--attempts',type=int,default=1100)
    args=p.parse_args()
    base=ROOT/'clearance';base.mkdir(exist_ok=True)
    key=args.code;dest=base/f'{key}.jsonl';meta=base/f'{key}.json'
    jobs=list(islice(lines(ROOT/'probes'/dest.name),args.start,args.start+args.attempts))
    jobs=sorted(jobs,key=lambda r:(r['map'],r['log'],r['index']))
    good=[];why=Counter();n=0
    if meta.exists():
        saved=read(meta);good=saved['accepted'];n=saved['seen'];why.update(saved['rejected'])
    native=NativeVerifier(ROOT/'metric-cache')
    geometry.road_map=lru_cache(4)(geometry.road_map.__wrapped__)
    def save():
        save_json(meta,dict(seen=n,accepted=good,rejected=why))
        emit(dest,good);print(key,n,len(good),why.most_common(3),flush=True)
    for r in jobs[n:]:
        if len(good)>=args.goal:break
        n+=1
        try:
            h=Host(Scene(r['log'],r['index']))
            reason='road_context'
            for case in layouts(h,r,key):
                chosen,reason=assess(h,case,native)
                if chosen:
                    good.append(chosen);break
            if reason:why[reason]+=1
        except (ValueError,KeyError,AssertionError,OSError,IndexError) as e:
            why[type(e).__name__]+=1
            if why[type(e).__name__]==1:print('REJECTION',str(e)[:120],flush=True)
        if n%50==0:save()
    save()
if __name__=='__main__':main()
