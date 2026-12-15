"""Private Shapely oracle for the two measured worlds. Only probes exist before the blind lock."""

import argparse
from hashlib import sha256
from time import perf_counter,process_time

import numpy as np

from motion_dynamic_cert_io import OUT,OLD,TASK,TIMES,KINDS,read,write,load,arrays,digest
from world_motion_physics_check import upstream


def exact_acceleration(ident,key):
    x=int.from_bytes(sha256(("dynamic-cert-v1/"+key+"/"+ident).encode()).digest()[:8],"big")
    return 3*((x+.5)/2**64)-1.5


def separation(v,a):
    # Independently integrate to the stop time; the certificate uses a separate endpoint implementation.
    stop=-v/a if a<0 else np.inf
    t=np.minimum(TIMES,stop)
    return v*t+.5*a*t*t


def cases():
    geo={r["id"]:r for r in read(OLD/"true-geometry-audit.json")["rows"]}
    complete=load(OUT/"public-paths.npz")
    for i,ident in enumerate(complete["id"]):
        g=geo[ident]
        if not g["in_grid_bounds"] or not g["source_lane_matches_assumption"]:raise ValueError(ident)
        a=exact_acceleration(ident,"a");b=exact_acceleration(ident,"b")
        yield complete,i,ident,g,((a,a),(a,b),(0.,0.))


def targets(g,speed,a):
    yaw=g["yaw_deviation_rad"];lateral=g["lateral_deviation_m"]
    along=separation(speed,a)
    return np.column_stack((g["gap_m"]+along*np.cos(yaw),lateral+along*np.sin(yaw),np.full(17,yaw)))


def polygon_row(path,width,length):
    rectangle=upstream().rectangle
    return np.asarray([rectangle(float(x),float(y),width,length,float(yaw)) for x,y,yaw in path],dtype=object)


def score(probes_only):
    if not probes_only:
        lock=read(OUT/"blind-lock.json")
        if lock["predictions_sha256"]!=digest(OUT/"blind-predictions.npz"):raise ValueError("No intact blind lock")
    count=2 if probes_only else 28
    score=[];accs=[];gaps=[]
    start=perf_counter();cpu=process_time()
    for data,i,ident,g,regimes in cases():
        paths=data["paths"][i,:count]
        ego=np.array([polygon_row(path,1.6,3.) for path in paths],dtype=object)
        result=[]
        for params in regimes:
            row=[]
            for speed,a in zip(data["speeds"][i],params,strict=True):
                other=polygon_row(targets(g,speed,a),g["width_m"],g["length_m"])
                row.append(np.where(upstream().shapely.intersects(ego,other[None,:]).any(1),1,-1))
            result.append(row)
        score.append(result);accs.append(regimes);gaps.append(g["gap_m"])
    packed=np.asarray(score,dtype=np.int8)
    name="dynamics-probes" if probes_only else "private-truth"
    arrays(OUT/(name+".npz"),id=data["id"],regimes=np.asarray(KINDS),contact=packed)
    if not probes_only:
        assert np.array_equal(packed[:,:,:,:2],load(OUT/"dynamics-probes.npz")["contact"])
        arrays(OUT/"private-accelerations.npz",id=data["id"],acceleration=np.asarray(accs),gap=np.array(gaps))
        with np.load(OLD/"verified-contacts.npz") as old:assert np.array_equal(packed[:,2],old["actual"])
    write(OUT/(name+"-receipt.json"),{"calls":int(packed.size),"shape":list(packed.shape),
        "sha256":digest(OUT/(name+".npz")),"public_sha256":digest(OUT/"public-paths.npz"),
        "blind_lock_sha256":None if probes_only else digest(OUT/"blind-lock.json"),
        "wall_s":perf_counter()-start,"cpu_s":process_time()-cpu,"oracle":"upstream HUGSIM create_rectangle + Shapely intersects at all 17 ticks",
        "shapely":upstream().shapely.__version__})
    print(name,packed.shape,flush=True)


def panel():
    from world_action_menu import longitudinal_menu
    from world_gap_shift_scores import ego_state,current_menu
    from world_pair_physics import controls_for_native,rollout_ego,wheelbase
    from native_il_action_menu import localize
    original=TASK/"inputs/world-gap-shift"
    roster={c["id"]:c for c in read(original/"manifest.json")["cases"]}
    group=set();rows=[]
    source=sorted(cases(),key=lambda item:sha256(("dynamic-cert-panel-v1/"+item[2]).encode()).digest())
    for data,i,ident,g,params in source:
        grp=str(data["group"][i])
        if grp in group:continue
        group.add(grp)
        c=roster[ident];ego=ego_state(c)
        folder=original/"rendered"/ident
        plans=current_menu(c,read(folder/"REPEATED_CURRENT.json"),read(folder/"RENDER.json"))
        controls=longitudinal_menu(ego,16)
        for pi in (0,3):controls.append(controls_for_native(plans[pi],ego,horizon_s=4.))
        all_actions={}
        for ix,ctl in zip((0,1,2,5),controls,strict=True):
            states=rollout_ego(ego,ctl)
            replay=localize(states,ego)
            intended=data["paths"][i,ix]
            original_error=np.abs(replay-intended).max(0)
            # Reconstruct exactly the recorded 4 Hz state path. Nonlinear controller reruns may differ by micrometres.
            heading=intended[:-1,2]
            speed=4*np.sum(np.diff(intended[:,:2],axis=0)*np.stack((np.cos(heading),np.sin(heading)),axis=1),axis=1)
            dyaw=np.arctan2(np.sin(np.diff(intended[:,2])),np.cos(np.diff(intended[:,2])))
            steer=np.arctan(np.divide(-4*wheelbase()*dyaw,speed,out=np.zeros_like(speed),where=np.abs(speed)>1e-10))
            for t in np.flatnonzero(np.abs(speed)<=1e-10):
                steer[t]=ego[4] if t==0 else steer[t-1]
            exact_ctl=4*np.column_stack((np.diff(np.r_[ego[3],speed]),np.diff(np.r_[ego[4],steer])))
            states=rollout_ego(ego,exact_ctl);replay=localize(states,ego)
            if not np.allclose(replay,intended,rtol=0,atol=1e-9):raise ValueError("Exact command path mismatch")
            all_actions[str(data["actions"][ix])]={"controls_16_acceleration_steer_rate":exact_ctl.tolist(),
                 "recomputed_original_controller_controls":ctl.tolist(),"recomputed_controller_max_abs_xyyaw":original_error.tolist(),
                 "exact_template_max_abs_xyyaw":np.abs(replay-intended).max(0).tolist(),
                 "local_ego_xyyaw_17":replay.tolist(),"global_ego_xyyaw_speed_steer_17":states.tolist()}
        motion={}
        angle=ego[2];c0,s0=np.cos(angle),np.sin(angle)
        for k,aa in zip(KINDS[:2],params[:2],strict=True):
            motion[k]={}
            for world,v,a in zip(("slow","fast"),data["speeds"][i],aa,strict=True):
                local=targets(g,v,a);xy=local[:,:2]@np.array([[c0,s0],[-s0,c0]])+ego[:2]
                motion[k][world]={"v0_mps":float(v),"a_mps2":a,"local_center_xyyaw_17":local.tolist(),
                    "global_boxes_xy_z_w_l_h_yaw_17":np.c_[xy,np.zeros(17),np.full(17,g["width_m"]),
                        np.full(17,g["length_m"]),np.full(17,1.5),local[:,2]+angle].tolist()}
        rows.append({"id":ident,"group":grp,"sample_seconds":TIMES.tolist(),"ego_at_decision":ego.tolist(),
                     "worlds":motion,"ego_actions":all_actions,"actor_w_l": [g["width_m"],g["length_m"]]})
        if len(rows)==4:break
    write(OUT/"private-native-panel.json",{"scope":"Private native replay; never used in blind predictions",
         "actor_box_z_h":"placeholder z=0,h=1.5 for 2D foreground tests; native runner may use source z/height",
         "controls":"each row [acceleration m/s^2, steer_rate rad/s], step 0 sets t0 to 0.25 s",
         "selection":"first four distinct reconstruction groups using SHA256(dynamic-cert-panel-v1/id)", "rows":rows})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("probes","targets","panel"))
    arg=p.parse_args().stage
    if arg=="panel":panel()
    else:score(arg=="probes")
