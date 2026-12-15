"""Privileged geometry baselines and real HUGSIM queries, isolated from the teacher."""
from contextlib import nullcontext
import inspect
from pathlib import Path
import sys
from time import monotonic
from unittest.mock import patch

import numpy as np

from hug_geometry import actual_box_geometry,route_guard
from study_common import TASK,PILOT,digest

sys.path.append(str(PILOT/"src"))


def world_tracks(case,displacement):
    box=np.asarray(case["actor_boxes_prefix"]["slow"][-1],dtype=float)
    other=np.asarray(case["actor_boxes_prefix"]["fast"][-1],dtype=float)
    if not np.array_equal(box,other):
        raise ValueError("The interventions must start at a common actor anchor")
    ego=np.asarray(case["ego_states_prefix"][-1]["ego_box"])
    c,s=np.cos(ego[6]),np.sin(ego[6])
    delta=box[:2]-ego[:2]
    gap,lateral=np.array([[c,s],[-s,c]])@delta
    if not (abs(lateral)<1e-7 and abs(np.angle(np.exp(1j*(box[6]-ego[6]))))<1e-7
            and 0<=gap<=100 and 1<=box[4]<=15 and .5<=box[3]<=4.5):
        raise ValueError("The registered one-actor geometry domain does not contain this case")
    tracks=np.broadcast_to(box,(*displacement.shape,7)).copy()
    tracks[:,:,:2]+=displacement[:,:,None]*np.array([np.cos(box[6]),np.sin(box[6])])
    return tracks


def route_public(case,ego):
    from world_motion_env_run import road,static_bank
    from world_native_query import public_route
    spec=static_bank()[case["clear"]["scenario_id"]]
    route=public_route(road(spec["ground_parameters"])[0])
    eligible,margins=route_guard(ego,route)
    return spec,eligible,margins


def full_geometry(spec,ego,actors):
    from world_motion_env_run import background_on_cpu,route_on_cpu,static_checkpoint
    # Report checkpoint decode and indexing separately. Perform one explicit
    # cold load per scene, then time a second full calculation on the same cache.
    static_checkpoint.cache_clear()
    tick=monotonic()
    hits,margins=actual_box_geometry(ego,actors)
    front_seconds=monotonic()-tick
    tick=monotonic()
    static_checkpoint(spec["scene_model"])
    cold_seconds=monotonic()-tick
    t=monotonic()
    background=np.asarray([background_on_cpu(spec,track) for track in ego])
    dist,complete=map(np.array,zip(*(route_on_cpu(spec,x) for x in ego)))
    failure=hits[:,:,1:] | background[None,:,1:] | (dist[None,:,1:]>10)
    success=complete[:,1:]>=1
    terminated=failure|success[None]
    first=np.argmax(terminated,axis=2)
    first_success=np.take_along_axis(np.broadcast_to(success,terminated.shape),first[:,:,None],axis=2)[:,:,0]
    y=terminated.any(axis=2)&~first_success
    warm_seconds=monotonic()-t+front_seconds
    return {"labels":y.astype(int).tolist(),"foreground":hits[:,:,1:].any(axis=2).astype(int).tolist(),
            "background_collision":background[:,1:].any(axis=1).astype(int).tolist(),
            "closest_absolute_sat_margin_m":float(abs(margins[:,:,1:]).min()),"foreground_seconds":front_seconds,
            "cold_checkpoint_index_seconds":cold_seconds,"all_cells_after_index_seconds":warm_seconds}


def configure(shard):
    import qwen_hugsim as core
    import world_view_render as renderer
    with patch.object(core,"RUNTIME",TASK/"env/hug-runtime"),patch.object(renderer,"PILOT",TASK):
        renderer.configure(core,shard,"hug-native")
    return core


class NativeOracle:
    def __init__(self,core,case,controls,ego,actors,directory):
        from world_view_render import start_environment
        self.wrapper,self.setup_seconds,_=start_environment(core,case,directory)
        self.env=self.wrapper.unwrapped
        self.step_source=Path(inspect.getsourcefile(type(self.env).step)).resolve()
        self.step_sha256=digest(self.step_source)
        self.case=case
        self.controls=controls
        self.ego=ego
        self.actors=actors

    def run(self,w,a,render=False):
        import torch
        from world_motion_env_run import native_contacts
        from world_motion_render import native_actor
        from world_view_render import restore_ego
        env=self.env
        archived=self.case["ego_states_prefix"][-1]
        actor=self.actors[w]
        direction=[np.cos(actor[0,6]),np.sin(actor[0,6])]
        velocity=np.diff(actor[:,:2],axis=0)@direction/.25
        aid,=env.planner.stats
        if type(env.planner.controller[aid]).__name__!="ConstantPlanner":
            raise ValueError("Unexpected native agent policy")
        torch.cuda.synchronize()
        start=monotonic()
        restore_ego(env,archived,self.case["steering"])
        x,y,_,_,_,_,yaw=actor[0]
        mount=self.case["actor_asset_mount_height"]
        env.planner.stats[aid]=torch.tensor([-y,x,mount,yaw,velocity[0]],dtype=torch.float32)
        native_actor(env,aid,actor[0],mount)
        poses=[]
        actor_error=0.
        footprint_error=0.
        first_render_shapes={}
        terminal_reason=[]
        events=[]
        ctx=nullcontext() if render else patch.object(env,"_get_obs",return_value={})
        with ctx,native_contacts() as contact:
            for t,(u,v) in enumerate(zip(self.controls[a],velocity,strict=True),1):
                env.planner.stats[aid][4]=float(v)
                contact.clear()
                obs,reward,terminated,truncated,info=env.step({"acc":float(u[0]),"steer_rate":float(u[1])})
                if truncated or len(info["obj_boxes"])!=1 or set(contact)!={"foreground","background"}:
                    raise ValueError("Unexpected HUGSIM terminal or geometry interface")
                if any(contact.values())!=bool(info["collision"]) or info["timestamp"]!=archived["timestamp"]+t*.25:
                    raise ValueError("Native clock or collision receipt changed")
                if render and t==1:first_render_shapes={name:list(v.shape) for name,v in obs["rgb"].items()}
                poses.append([*info["ego_box"][:2],info["ego_box"][6],info["ego_velo"],info["ego_steer"]])
                abox=np.asarray(info["obj_boxes"][0])
                actor_error=max(actor_error,float(abs(abox[:2]-actor[t,:2]).max()),abs(float(np.angle(np.exp(1j*(abox[6]-actor[t,6]))))))
                footprint_error=max(footprint_error,float(abs(abox[3:5]-actor[t,3:5]).max()))
                completion,dist=map(float,env.route_completion)
                events.append([int(contact["foreground"]),int(contact["background"]),int(dist>10),int(completion>=1)])
                if terminated:
                    terminal_reason=[name for name,yes in zip(("front","background","offroute","goal"),events[-1]) if yes]
                    break
        torch.cuda.synchronize()
        elapsed=monotonic()-start
        error=float(np.max(abs(np.asarray(poses)-self.ego[a,1:len(poses)+1])))
        if error>=1e-6 or actor_error>=2e-4 or footprint_error>=1e-6 or (bool(terminal_reason)!=bool(terminated)):
            raise ValueError(f"Native/full-geometry tracking mismatch: {error}, {actor_error}, {footprint_error}")
        return {"bit":int(reward<0),"steps":t,"terminal":terminal_reason,"step_flags":events,
                "elapsed_s":elapsed,"ego_max_delta":error,"actor_xy_yaw_max_delta":actor_error,
                "actor_footprint_max_delta":footprint_error,"rgb_shapes":first_render_shapes}

    def close(self):
        self.wrapper.close()
