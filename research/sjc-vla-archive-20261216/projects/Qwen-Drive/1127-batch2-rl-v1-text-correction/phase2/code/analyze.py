"""Sign convention: left normal of baseline path tangent at matched arclength."""
import numpy as np
from paths import PHASE,RUN,SEEDS,TOKENS,WORK,read,write

def at_distance(series, arc, distance):
    if distance>arc[-1]+1e-9 or distance<=0:
        return None
    return np.array([np.interp(distance,arc,series[:,k]) for k in (0,1)])

def detail(token, variant):
    folder=RUN/"jobs"/token
    def data(name):
        path=folder/name
        return read(path/"inference.json")["runs"],read(path/"score.json")
    card=read(PHASE/"cards"/f"{token}.json")
    base,bs=data("original"); candidate,cs=data(variant)
    axes=card['axis']; direction=card['direction']
    rows={}
    for seed in map(str,SEEDS):
        baseline,cur=bs["runs"][seed],cs["runs"][seed]
        b,f=baseline["feedback"],cur["feedback"]
        event=min(t for t in baseline["simulated_events"].values() if t is not None)
        ix=max(0,round(event/0.1)-1)
        poses=np.array(baseline["simulated_poses"]); obs=np.array(cur["simulated_poses"])
        ba=np.array(b["arc_m"]); ca=np.array(f["arc_m"])
        station=ba[ix]; normal=np.array([-np.sin(poses[ix,2]), np.cos(poses[ix,2])])
        xy=at_distance(obs,ca,station)
        lateral=None if xy is None else float(np.dot(xy-poses[ix,:2], normal))
        head=np.unwrap(obs[:,2]); hp=None if xy is None else float(np.rad2deg(np.arctan2(
            np.sin(np.interp(station,ca,head)-poses[ix,2]),np.cos(np.interp(station,ca,head)-poses[ix,2]))))
        def worst_at_station(source,arc):
            return min(np.interp(station,arc,col) for col in np.array(source["corner_margins_m"]).T)
        margin_station=None if xy is None else float(worst_at_station(f,ca)-worst_at_station(b,ba))
        native=np.array(candidate[seed]["native_trajectory"])[:40,:2]-np.array(base[seed]["native_trajectory"])[:40,:2]
        sub=np.array(candidate[seed]["submitted_trajectory"])[:,:2]-np.array(base[seed]["submitted_trajectory"])[:,:2]
        assert np.array_equal(native[4::5],sub)
        sim=obs[1:,:2]-poses[1:,:2]
        objective=(ca[-1]-ba[-1]) if axes=="longitudinal" else lateral
        def peak(delta):return float(np.linalg.norm(delta,axis=1).max())
        rows[seed]=dict(response_m=None if objective is None else float(direction*objective),
                        distance_delta_m=float(ca[-1]-ba[-1]), lateral_delta_m=lateral, yaw_delta_deg=hp,
                        reference_station_m=float(station),reference_time_s=ix/10, end_speed_delta_mps=f["speed_mps"][-1]-b["speed_mps"][-1],
                        min_margin_delta_m=f["min_margin_m"]-b["min_margin_m"], margin_delta_at_station_m=margin_station,
                        offroad_frames=f["offroad_frames"],baseline_offroad_frames=b["offroad_frames"],
                        first_corner=f["first_corner"],min_margin_m=f["min_margin_m"],
                        original_conflicts=f["track_clearance"],pdms=cur["metrics"]["score"],passed=cur["pass"],
                        native_max_4s_m=peak(native),submitted_max_4s_m=peak(sub),simulated_max_4s_m=peak(sim),
                        simulated_max_8points_m=peak(sim[4::5]))
    k=str(SEEDS[1])
    return dict(rows=rows,accepted=cs["accepted"],mean=cs["mean_pdms"],token_count=len(candidate[k]["closed_assistant_token_ids"]),
                mrope_anchor=candidate[k]["mrope_anchor"])

def diagnostic():
    result={}
    for token in TOKENS:
        folder=RUN/"jobs"/token
        if not (folder/"target/score.json").exists() or not (folder/"paraphrase/score.json").exists():continue
        card=read(PHASE/"cards"/f"{token}.json")
        original=detail(token,"original"); control=detail(token,"paraphrase"); target=detail(token,"target")
        a=[control['rows'][str(s)]['response_m'] for s in SEEDS]
        b=[target['rows'][str(s)]['response_m'] for s in SEEDS]
        valid=all(x is not None for x in a+b)
        gap=[y-x if x is not None and y is not None else None for x,y in zip(a,b)]
        stable=valid and all(y>0 and d>0 for y,d in zip(b,gap))
        result[token]={"axis":card['axis'],"direction":card['direction'],"original":original,"control":control,
                      "target":target,"valid":valid,"stable":stable,"difference_m":gap}
    write(RUN/"diagnosis.json",result)
    return result

if __name__=="__main__":
    for t,v in diagnostic().items():
        print(t,v['axis'],v['stable'],v['target']['accepted'],v['difference_m'])
