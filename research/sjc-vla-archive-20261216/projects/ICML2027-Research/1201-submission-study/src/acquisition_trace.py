"""Verified cross-ego reuse of nuPlan v1.2 IDM rollouts on one unsealed development scene.

Temporary instrumentation observes the native radius filter and the numerical
inputs to each native agent.propagate in native within-tick execution order.
No reference target trace is an input to the certificate.
"""
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from types import MethodType

import numpy as np
from scipy.spatial.distance import cdist
from shapely.ops import nearest_points

import engine_nuplan as e
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.geometry.transform import rotate_angle
from nuplan.planning.metrics.utils.expert_comparisons import principal_value

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"results/engine-guard-smoke/d1bf2624a83a566f.json"


def read_pose_without_cache_write(agent):
    # v1.2 to_se2() can populate the mutable full-agent pose cache. Extra
    # provenance reads must not change when the native path sees this cache.
    flag,cached=agent._requires_state_update,agent._full_agent_state
    try:
        return agent.to_se2()
    finally:
        agent._requires_state_update,agent._full_agent_state=flag,cached


def capture_manager(manager,audit,filters,timings):
    original_intersects=manager.agent_occupancy.intersects
    def audited_intersects(geometry):
        candidates=original_intersects(geometry)
        start=perf_counter()
        evt=audit[-1]
        # If changing winners would change native cache writes, numeric parity
        # alone is insufficient. Inspect flags before parent-selection reads.
        evt["parent_reads_pure"]=all(not manager.agents[k]._requires_state_update
                                     for k in evt["members"] if k in manager.agents)
        timings["extra_hook_reads_s"]+=perf_counter()-start
        return candidates
    manager.agent_occupancy.intersects=audited_intersects
    original_filter=manager._filter_agents_out_of_range
    def filter_step(ego,radius):
        start=perf_counter()
        keys=list(manager.agents)
        xy=np.asarray([read_pose_without_cache_write(manager.agents[k]).point.array for k in keys]).reshape(-1,2)
        timings["extra_hook_reads_s"]+=perf_counter()-start
        original_filter(ego,radius)
        start=perf_counter()
        filters[manager.agent_occupancy.index]=(xy,float(radius),np.asarray([k in manager.agents for k in keys],bool))
        timings["extra_hook_reads_s"]+=perf_counter()-start
    manager._filter_agents_out_of_range=filter_step
    for key,agent in manager.agents.items():
        original=agent.propagate
        def observe(lead,tspan,*,key=key,agent=agent,original=original):
            start=perf_counter()
            evt=audit[-1]
            evt.update(actor=key,actual=(lead.progress,lead.velocity,lead.length_rear),heading=read_pose_without_cache_write(agent).heading,
                       free=(agent.get_progress_to_go(),0.,agent.length/2.),
                       dynamics={k:(manager.agents[k].velocity,read_pose_without_cache_write(manager.agents[k]).heading)
                                 for k in evt["members"] if k!=key and k in manager.agents})
            timings["extra_hook_reads_s"]+=perf_counter()-start
            return original(lead,tspan)
        agent.propagate=observe


def anchor(sc,manager,leader,scripted,egos,plan):
    filters={};audit=[];timings=Counter()
    class ObservedReactive(e.ReactiveWithLeader):
        def _get_idm_agent_manager(self):
            fresh=self._idm_agent_manager is None
            native=super()._get_idm_agent_manager()
            if fresh:
                capture_manager(native,audit,filters,timings)
            return native
    obs=ObservedReactive(sc,leader,scripted,manager,audit)
    history=e.rollout(sc,e.CachedEgoController(egos),obs,plan)
    if len(filters)!=len(egos)-1 or not all("actual" in v for v in audit):
        raise ValueError(("incomplete instrumentation",len(filters),len(egos),len(audit),
                          sum("actual" in v for v in audit)))
    return {"events":audit,"filters":filters,"history":history,"lead":scripted,"egos":egos,"instrumentation":dict(timings)}


def input_for(token,distance,ev,ego):
    if "ego" in token:
        velocity=ego.dynamic_car_state.rear_axle_velocity_2d
        speed=np.hypot(velocity.x,velocity.y)
        relative=ego.rear_axle.heading-ev["heading"]
    elif "stop_line" in token:
        speed,relative=0.,0.
    elif token in ev["dynamics"]:
        speed,heading=ev["dynamics"][token]
        relative=heading-ev["heading"]
    else:
        speed,relative=0.,0.
    projection=rotate_angle(StateSE2(speed,0,0),principal_value(relative)).x
    return (distance,projection,0.)


def certify(source,target_egos,target_lead,leader):
    """Inductively match all native numerical read tuples, including possible new candidates."""
    if len(target_egos)!=len(source["egos"]) or len(target_lead)!=len(source["lead"]):
        return False,"horizon_mismatch",{}
    edits={};checked=Counter()
    for i,(xy,radius,keep) in source["filters"].items():
        ego=target_egos[i-1]
        mask=cdist(np.expand_dims(ego.center.point.array,axis=0),xy).ravel()<=radius
        if not np.array_equal(mask,keep):
            return False,"presence_radius",dict(checked)
        checked["radius_filters"]+=1
        src_ego=source["egos"][i-1]
        sg=src_ego.car_footprint.geometry
        tg=ego.car_footprint.geometry
        changed={}
        if not sg.equals_exact(tg,0):changed["ego"]=tg
        new=target_lead[i].box.geometry
        if not source["lead"][i].box.geometry.equals_exact(new,0):changed[leader]=new
        same_motion=(src_ego.dynamic_car_state.rear_axle_velocity_2d.x==ego.dynamic_car_state.rear_axle_velocity_2d.x
                     and src_ego.dynamic_car_state.rear_axle_velocity_2d.y==ego.dynamic_car_state.rear_axle_velocity_2d.y
                     and src_ego.rear_axle.heading==ego.rear_axle.heading)
        edits[i]=(ego,changed,same_motion)
    for ev in source["events"]:
        ego,edits_at_step,same_motion=edits[ev["index"]]
        if not edits_at_step and same_motion:
            # Identical *full* selector inputs, insertion order and geometry
            # reproduce the source choice even if native spatial distances tie.
            checked["identical_selector_inputs"]+=1
            continue
        objects=ev["members"].copy()
        for token,polygon in edits_at_step.items():
            objects.pop(token,None)
            if polygon.intersects(ev["query"]):objects[token]=polygon
        me=ev["actor"]
        source_parent=ev["nearest"][1] if ev["nearest"] else None
        if len(objects)==1:
            plausible=[None]
            candidates=[ev["free"]]
        else:
            distances={}
            for token,polygon in objects.items():
                # Mirrors v1.2 STRtreeOccupancyMap._get_other_geometries.
                if token not in me:
                    a,b=nearest_points(objects[me],polygon)
                    distances[token]=a.distance(b)
            if not distances:return False,"unsupported_nearest",dict(checked)
            low=min(distances.values())
            # Guard floating ties with an outward pad. Each plausible nearest
            # must induce exactly the original numerical triple, including speed.
            plausible=[k for k,d in distances.items() if d<=low+1e-8]
            candidates=[input_for(k,distances[k],ev,ego) for k in plausible]
        if not ev["parent_reads_pure"] and any(k!=source_parent for k in plausible):
            return False,"changed_stateful_cache_read",dict(checked)
        if not candidates or any(tuple(c)!=ev["actual"] for c in candidates):
            return False,"changed_or_ambiguous_numeric_read",dict(checked)
        checked["native_agent_reads"]+=1
    return True,"all_numeric_inputs_and_retained_agents_equal",dict(checked)


def score_source(source,egos,scripted,leader,route):
    actors=[[obj for obj in step.observation.tracked_objects if obj.track_token!=leader]+[lead]
            for step,lead in zip(source["history"].data,scripted,strict=True)]
    hits=e.vector_contacts(egos,actors,leader)
    return hits,e.label(hits,route)


def run():
    e.CACHE=ROOT/"logs/acquisition-trace-cache"
    e.CACHE.mkdir(parents=True,exist_ok=True)
    rec=json.loads(BASE.read_bytes())
    # Read only publicly known scenario/control settings from this prior, open smoke.
    sc=e.Window(rec["scenario"],rec["run"]["seconds"])
    lead_id=rec["scenario"]["leader"]
    leads=e.lead_worlds(sc,rec["scenario"],e.WORLDS)
    selected=rec["run"]["actions"]
    plans=e.references(sc,rec["run"]["seconds"],[x for x in e.CONTROLS if x[0] in selected])
    proposals,errors=e.native_proposals(sc,rec["run"]["seconds"],[a for a in selected if a in e.UPSTREAM_ACTIONS])
    if errors:raise ValueError(errors)
    plans.update(proposals)
    manager=e.ReactiveWithLeader(sc,lead_id,next(iter(leads.values())))._get_idm_agent_manager()
    options={}
    for a,plan in plans.items():
        egos=e.replay_ego(sc,plan);route=e.route_metrics(sc,egos)
        all_clear=e.reachable_all_clear(sc,egos,manager.agents,lead_id)
        for w,scripted in leads.items():
            known=[[obj for obj in fr.tracked_objects if obj.tracked_object_type.name in e.OPEN_TYPES]+[lead]
                   for fr,lead in zip(sc.detections,scripted)]
            known_hits=e.vector_contacts(egos,known,lead_id)
            hard=0 if not e.label(known_hits,route) else (1 if all_clear else None)
            options[a,w]=(egos,route,plan,scripted,hard)
    # These source responses are the only rollouts made available to the planner.
    # Run two independently billed passes; there is no uncharged cross-policy sharing.
    passes={};diagnostic_sources=None
    for mode in ("within_action","across_action"):
        anchors={}; rows=[]; timer=perf_counter()
        for (a,w),(egos,route,plan,scripted,hard) in options.items():
            if hard is not None:
                rows.append({"target":[a,w],"decision":"known_geometry","bit":hard})
                continue
            src=None; reject=Counter();ct=perf_counter()
            anchor_keys=sorted(anchors,key=lambda k:(k[0]!=a,k[1]!=w,k))
            for key in anchor_keys:
                if mode=="within_action" and key[0]!=a:continue
                ok,why,counts=certify(anchors[key],egos,scripted,lead_id)
                if ok:src=key;break
                reject[why]+=1
            guard_time=perf_counter()-ct
            if src is None:
                start=perf_counter()
                cache=anchor(sc,manager,lead_id,scripted,egos,plan)
                paid=perf_counter()-start
                # Source self-replay checks instrumentation and the exact native clock.
                ok,why,counts=certify(cache,egos,scripted,lead_id)
                if not ok:raise ValueError(("identity guard did not verify its own source",why,counts))
                anchors[a,w]=cache;src=(a,w);kind="native_anchor"
            else:
                paid=0.;kind="cross_action" if src[0]!=a else "same_action"
            hits,bit=score_source(anchors[src],egos,scripted,lead_id,route)
            rows.append({"target":[a,w],"source":list(src),"decision":kind,"bit":bit,"hits":hits,
                         "queries_checked":counts,"guard_wall_s":guard_time,"native_anchor_wall_s":paid,
                         "rejected_anchor_reasons":dict(reject)})
        if mode=="within_action":diagnostic_sources=anchors
        passes[mode]={"elapsed_s":perf_counter()-timer,"rows":rows,"n_anchors":len(anchors),
                      "source_events":{"/".join(k):len(v["events"]) for k,v in anchors.items()},
                      "source_instrumentation":{"/".join(k):v["instrumentation"] for k,v in anchors.items()}}
    # Only after schedules are complete, compare against the old target native receipts.
    oracle={(q["action"],q["world"]):q for q in rec["rows"] if q["mode"]=="reactive"}
    for data in passes.values():
        if set(oracle)!={tuple(q["target"]) for q in data["rows"]}:raise ValueError("incomplete menu")
        for q in data["rows"]:
            true=oracle[tuple(q["target"])]
            if q["bit"]!=true["bit"] or ("hits" in q and q["hits"]!=true["native_hits"]):
                raise ValueError(("mismatch",q,true))
        data["mismatched_whole_table_bits"]=0
    diagnostic=[]
    for src,anchor_src in diagnostic_sources.items():
        for target,anchor_target in diagnostic_sources.items():
            if src[1]!=target[1] or src[0]==target[0]:continue
            egos,route,_,scripted,_=options[target]
            src_frames=e.history_geometry(anchor_src["history"]);tgt_frames=e.history_geometry(anchor_target["history"])
            peak=0.;missing=set();first=None
            for i,(a,b) in enumerate(zip(src_frames,tgt_frames,strict=True)):
                missing.update((a.keys()^b.keys())-{lead_id})
                gap=max((math.hypot(a[k][0]-b[k][0],a[k][1]-b[k][1]) for k in a.keys()&b.keys() if k!=lead_id),default=0.)
                if gap>.01 and first is None:first=i
                peak=max(peak,gap)
            naive_hits,naive_bit=score_source(anchor_src,egos,scripted,lead_id,route)
            diagnostic.append({"source":list(src),"target":list(target),"first_bg_displacement_over_cm_step":first,
                               "max_bg_center_displacement_m":peak,"presence_differences":len(missing),
                               "unsafe_replay_bit_equal":bool(naive_bit==oracle[target]["bit"]),
                               "unsafe_replay_hits_equal":bool(naive_hits==oracle[target]["native_hits"])})
    result={"source_native_receipt":str(BASE.relative_to(ROOT)),"source_native_sha256":hashlib.sha256(BASE.read_bytes()).hexdigest(),
            "scope":"one previously opened native development scene; actual paid anchors; target exhaustive archived evidence only in the external comparison",
            "outputs_use_engine_pass_equals_one":True,"results":passes,"posthoc_cross_ego_diagnostics":diagnostic}
    path=ROOT/"results/acquisition-trace-smoke.json"
    path.write_text(json.dumps(result,indent=2)+"\n")
    print({k:(v["n_anchors"],dict(Counter(q["decision"] for q in v["rows"])),v["elapsed_s"]) for k,v in passes.items()})

if __name__=="__main__":run()
