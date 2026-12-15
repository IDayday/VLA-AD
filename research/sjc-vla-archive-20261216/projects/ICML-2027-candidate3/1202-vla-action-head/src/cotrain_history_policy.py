"""Causal and truly online inertia options in the independent eight-sample vocabulary."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import multiprocessing
from pathlib import Path
from time import monotonic

import numpy as np

from cotrain_history import HOME, METHODS, NAMES, contract, models, population
from credit_inertia import GRID, Tracker, choose, ctra_reference, identity, observation, publish, read, shift
from credit_inertia_agentinput import OVERLAP_STEPS, tracker_state
from credit_inertia_agentinput_export import load_arrays, pack
from credit_inertia_formal_data import frame_window
from tracking_geometry import activate_runtime


def name(head, mode, beta):
    return f"h{head}-{mode}-{int(round(beta*10000)):05d}"


class EightStepTracker(Tracker):
    """Initialize the same official simulator with a separate physical submission clock."""

    def __init__(self, runtime):
        activate_runtime("v2.2",runtime)
        from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
        from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
        from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
        from navsim.planning.simulation.planner.pdm_planner.scoring import pdm_comfort_metrics

        self.vehicle=get_pacifica_parameters()
        self.motion=TrajectorySampling(num_poses=8,interval_length=.5)
        self.sampling=TrajectorySampling(num_poses=40,interval_length=.1)
        self.simulator=PDMSimulator(self.sampling)
        self.comfort=pdm_comfort_metrics

    def run(self,obs,paths):
        from navsim.common.dataclasses import Trajectory
        from navsim.evaluate.pdm_score import get_trajectory_as_array,transform_trajectory

        if paths.ndim!=3 or paths.shape[1:]!=(8,3):
            raise ValueError("Native clean submission must have eight .5-second command poses")
        ego=self.ego_state(obs)
        commands=[transform_trajectory(Trajectory(path,self.motion),ego) for path in paths]
        dense=np.stack([get_trajectory_as_array(cmd,self.sampling,ego.time_point) for cmd in commands])
        tracked=self.simulator.simulate_proposals(dense,ego)
        if tracked.shape!=(len(paths),41,11) or not np.isfinite(tracked).all():
            raise ValueError("Independent trajectory was not tracked on the standard 40-step plant")
        return tracked


def chain_edges(rows):
    index={row["token"]:i for i,row in enumerate(rows)}
    previous=np.full(len(rows),-1,dtype=np.int32)
    clock=np.empty(len(rows),dtype=np.int64)
    for j,row in enumerate(rows):
        _,frames=frame_window(row)
        cur=observation(frames[-1],row["session"])
        before=observation(frames[-2],row["session"])
        clock[j]=cur.clock_us
        i=index.get(before.token)
        chain=row.get("chain",row["log_name"])
        if i is not None and row.get("allowed_memory_predecessor",before.token)==before.token and (
                rows[i].get("chain",rows[i]["log_name"])==chain and shift(before,cur)==OVERLAP_STEPS):
            previous[j]=i
    linked=previous>=0
    if (len(np.unique(previous[linked]))!=linked.sum()
            or (clock[previous[linked]]>=clock[linked]).any()
            or (previous[linked]==np.flatnonzero(linked)).any()):
        raise ValueError("An online edge would enter from the wrong recorded or synthetic branch")
    return previous,np.argsort(clock,kind="stable")


def initialize(runtime):
    global TRACKER
    TRACKER=EightStepTracker(runtime)


def physics(i):
    view=VIEWS
    local=view["local"][i]
    now=tracker_state(local[-1])
    prior=tracker_state(local[-2],prior=True)
    earlier=replace(tracker_state(local[-3],prior=True),clock_us=-500000)
    ctra=ctra_reference((earlier,prior,now))[4::5]
    masks=[]
    for h in range(2):
        recent=view["menu"][i,h]
        old_vla=int(view["prior_id"][i,h])
        tracked=TRACKER.run(now,COMMANDS[recent])
        candidate=[ctra]
        if old_vla>=0:
            candidate.append(COMMANDS[old_vla])
        preceding=TRACKER.run(prior,np.stack(candidate))
        deterministic=TRACKER.comfort_matrix(preceding,tracked,OVERLAP_STEPS)
        if i<4:
            a=np.repeat(preceding[:,OVERLAP_STEPS:],64,axis=0)
            b=np.tile(tracked[:,:-OVERLAP_STEPS],(len(preceding),1,1))
            expected=TRACKER.comfort.ego_is_two_frame_extended_comfort(a,b,np.arange(a.shape[1])*.1)
            np.testing.assert_array_equal(deterministic.ravel(),expected)
        if old_vla<0:
            deterministic=np.concatenate((deterministic,np.ones((1,64),dtype=bool)))
        if EDGES[i]>=0:
            prev_menu=view["menu"][EDGES[i],h]
            prev_executed=TRACKER.run(prior,COMMANDS[prev_menu])
            online=TRACKER.comfort_matrix(prev_executed,tracked,OVERLAP_STEPS)
            if i<4:
                a=prev_executed[[1,27],OVERLAP_STEPS:]
                b=tracked[[5,31],:-OVERLAP_STEPS]
                actual=TRACKER.comfort.ego_is_two_frame_extended_comfort(a,b,np.arange(a.shape[1])*.1)
                np.testing.assert_array_equal(online[[1,27],[5,31]],actual)
        else:
            online=np.ones((64,64),dtype=bool)
        masks.append((deterministic,online))
    return masks


def manifest(scope,root,menus,values,det,online,edges,order):
    if scope in ("TRAIN-fixture","TUNE-dev"):
        sels=[(h,mode,beta) for h in range(2) for mode in METHODS for beta in GRID if beta]
    else:
        selection=read(HOME/"TUNE-dev/SELECTION.json")
        if selection["result"]!="UPGRADE" or selection["contract"]!=contract("TUNE-dev"):
            raise ValueError("Expected the fixed development decision before any formal policy")
        sels=sorted({(h,mode,value["beta"]) for h,head in enumerate(NAMES)
                     for mode,options in selection["selected"][head].items() for value in options.values() if value["beta"]})
    configs=[(h,"base",0.) for h in range(2)]+sels
    policies=[]
    ids=[]
    for h,mode,beta in configs:
        slots=np.zeros(len(menus),dtype=np.int16)
        if mode in METHODS[:2]:
            k=METHODS.index(mode)
            slots=np.array([choose(score,bits,beta) for score,bits in zip(values[:,h],det[:,h,k],strict=True)])
        elif mode=="online":
            for i in order:
                previous=edges[i]
                # Carry this arm and beta's actual submitted predecessor, reset at every root or gap.
                compat=online[i,h,slots[previous]] if previous>=0 else None
                slots[i]=choose(values[i,h],compat,beta)
        selected=menus[np.arange(len(slots)),h,slots]
        key=name(h,mode,beta)
        path=root/(key+".npz")
        pack(path,token=VIEWS["token"],action_id=selected,poses=COMMANDS[selected].astype(np.float32),interval=.5)
        policies.append({"name":key,"path":str(path),"interval":.5})
        ids.append(selected)
    expected=np.stack([VIEWS["base"][:,h] for h in range(2)],axis=1)
    np.testing.assert_array_equal(np.stack(ids,axis=1)[:,:2],expected)
    publish(root/"POLICIES.json",{"policies":policies})
    return configs, np.stack(ids,axis=1)


def run(scope,workers):
    global COMMANDS,VIEWS,EDGES
    started=monotonic()
    root=HOME/scope
    stamp=contract(scope)
    proof=read(root/"INFERENCE.json")
    if (proof["status"],proof["contract"],proof["views_sha256"])!=("PASS",stamp,identity(root/"views.npz")):
        raise ValueError("Independent head inference failed coverage or freeze check")
    VIEWS=load_arrays(root/"views.npz")
    with np.load(models()[0]["geometry_file"],allow_pickle=False) as geometry:
        COMMANDS=geometry["poses"].astype(np.float64)
    if COMMANDS.shape!=(1024,8,3):
        raise ValueError("Independent command vocabulary must use native eight .5-second poses")
    rows=population(scope)
    if VIEWS["token"].tolist()!=[r["token"] for r in rows]:
        raise ValueError("Observation-only predictions and branch schedule differ")
    EDGES,order=chain_edges(rows)
    with ProcessPoolExecutor(max_workers=min(workers,len(rows)),initializer=initialize,
                             initargs=(root/"native-runtime",),
                             mp_context=multiprocessing.get_context("fork")) as pool:
        result=list(pool.map(physics,range(len(rows)),chunksize=3))
    det=np.stack([[r[0] for r in row] for row in result])
    online=np.stack([[r[1] for r in row] for row in result])
    menus=VIEWS["menu"]
    values=np.take_along_axis(VIEWS["score"],menus,axis=-1)
    configs, actions=manifest(scope,root,menus,values,det,online,EDGES,order)
    pack(root/"choices.npz",token=VIEWS["token"],names=np.array([name(*parts) for parts in configs]),
         action=actions,online_prev=EDGES,strict_reference=VIEWS["prior_id"]>=0,
         ctra_compat=det[:,:,0],prior_compat=det[:,:,1],online_bits=np.packbits(online.reshape(len(rows),2,-1),axis=-1))
    publish(root/"POLICY-PASS.json",{"status":"PASS","contract":stamp,"names":[name(*x) for x in configs],
            "configs":[list(x) for x in configs],"singletons":len(configs),"matrices":len(rows),
            "predictions_sha256":identity(root/"POLICIES.json"),"choices_sha256":identity(root/"choices.npz"),
            "causal_prior_per_head":(VIEWS["prior_id"]>=0).sum(0).tolist(),"online_adjacent_edges":int((EDGES>=0).sum()),
            "scores_read":0,"seconds":monotonic()-started})
    print(scope,len(rows),len(configs),"policies",int((EDGES>=0).sum()),"online links",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope",required=True)
    p.add_argument("--workers",required=True,type=int)
    a=p.parse_args()
    if not 1<=a.workers<=48:
        p.error("Use the task's authorized CPU allocation")
    run(a.scope,a.workers)
