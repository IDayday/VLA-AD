"""Freeze a transfer panel with identical first and final exposures across speeds."""

from collections import defaultdict
import json

import numpy as np

from feedback_data import save_json
from world_motion_design import ROOT, key
from world_pair_physics import DT, library, signed_margin


def offsets(relative_t, v_end, v_other, history=1.5):
    t = np.asarray(relative_t,dtype=float)
    accel = (v_end-v_other)/history
    middle = v_end*t + 0.5*accel*t*t
    start = -0.5*(v_end+v_other)*history
    out = np.where(t<=-history,start+v_other*(t+history),middle)
    return np.where(t>=0,v_end*t,out)


def run():
    primary=json.loads((ROOT/"manifest.json").read_text())
    worlds,pairs=library()
    by_group=defaultdict(list)
    for c in primary["cases"]:
        by_group[c["group"]].append(c)
    chosen=[]
    rejected=[]
    for group,eligible in sorted(by_group.items()):
        for c in sorted(eligible,key=lambda x:key("endpoint-transfer:"+x["id"])):
            t=(np.arange(c["decision_step"]+1)-c["decision_step"])*DT
            yaw=c["actor_anchor"]["yaw_rad"]
            centre=np.asarray(c["actor_anchor"]["xy_m"])
            axis=np.array([np.cos(yaw),np.sin(yaw)])
            dims=pairs[c["pair_id"]]["added_actor"]["wlh_m"]
            v=c["speed_m_s"]
            xy0=centre+offsets(t,v["slow"],v["fast"])[:,None]*axis
            xy1=centre+offsets(t,v["fast"],v["slow"])[:,None]*axis
            if not all(np.array_equal(xy0[j],xy1[j]) for j in (len(t)-7,len(t)-1)):
                raise RuntimeError("Endpoint construction failed")
            smallest=min(
                signed_margin([*obs["ego_box"][:2],obs["ego_box"][6]],[*xy,0,*dims,yaw])
                for locations in (xy0,xy1) for obs,xy in zip(c["ego_states_prefix"],locations,strict=True))
            if smallest<=0:
                rejected.append(c["id"])
                continue
            chosen.append({**c,"id":c["id"]+"-endpoints","parent_id":c["id"],
                           "history_profile":"equal_endpoints","min_prefix_foreground_margin_m":float(smallest)})
            break
    save_json(ROOT/"equal-endpoints.json",{"schema":1,"parent":"manifest.json","cases":chosen,
            "selection":"One input-hash-selected eligible gap per reconstruction, complete prefix before any contact.",
            "rejected_conflicting_prefix":rejected,"history_s":1.5,
            "future":"Identical to the matching constant-speed parent; the physical feedback cells are reused."})
    print("Frozen",len(chosen),"reconstructions; no utility read")


if __name__=="__main__":
    run()
