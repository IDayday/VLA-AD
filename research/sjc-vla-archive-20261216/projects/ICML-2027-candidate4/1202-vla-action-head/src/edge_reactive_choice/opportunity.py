"""Report source-only paired logged and reactive opportunities for deployment-sized menus."""

import argparse
from pathlib import Path

import numpy as np

from source_panel import ARMS, OLD, PILOT, ROOT, ROLES, bind, once, read, sha


PRIMARY = "drivor-mean"
SAFETY = ("no_at_fault_collisions","drivable_area_compliance","driving_direction_compliance",
          "traffic_light_compliance")
SEED = 271173


def verified(role, first, last):
    freeze=ROOT/"freeze.json"
    home=ROOT/role
    entry=read(home/"source.json")
    if entry["frozen"]!=sha(freeze) or bind(home/"source.npz")!=entry["source"]:
        raise ValueError(f"Changed registered source role {role}")
    source={}
    with np.load(home/"source.npz",allow_pickle=False) as arr:
        for key in arr.files:
            source[key]=arr[key] if key=="metric_names" else arr[key][first:last]
    records=[]
    for i,key in enumerate(source["tokens"],first):
        folder=ROOT/"reactive"/role
        proof=read(folder/f"{i:04}.json")
        path=folder/f"{i:04}.npz"
        if (proof["token"]!=key or proof["source_sha256"]!=entry["source"]["sha256"] or
                proof["output_sha256"]!=sha(path)):
            raise ValueError(f"Changed actual score {role}/{i}")
        with np.load(path,allow_pickle=False) as arr:
            if not np.array_equal(arr["metrics"],source["metric_names"]):
                raise ValueError("Incompatible logged and IDM native metrics")
            records.append(arr["values"])
    reactive = np.stack(records)
    if reactive.shape != (len(source["tokens"]),len(ARMS),len(source["metric_names"])):
        raise ValueError("Missing paired source labeling")
    source["idm_metrics"] = reactive
    source["idm"] = 100*reactive[:,:,source["metric_names"].tolist().index("score_no_ec")]
    return source


def bootstrap(recordings, replicates=5000):
    _, assignment, sizes = np.unique(recordings,return_inverse=True,return_counts=True)
    draw = np.random.default_rng(SEED).integers(len(sizes),size=(replicates,len(sizes)))
    denom = sizes[draw].sum(1)
    def summarize(number):
        sums=np.bincount(assignment,weights=number,minlength=len(sizes))
        ci=np.quantile(sums[draw].sum(1)/denom,[.025,.975])
        return {"mean":float(np.mean(number)),"ci95":ci.tolist()}
    return summarize


def safety_events(v, names):
    return v[..., [list(names).index(x) for x in SAFETY]]<=.5


def values(z):
    sizes = len(z["tokens"])
    row=np.arange(sizes)
    controls=np.full(sizes,ARMS.index(PRIMARY))
    idm, log, v1 = (z[k] for k in ("idm","log_v2","log_v1"))
    idm_failure=safety_events(z["idm_metrics"],z["metric_names"])
    log_failure=safety_events(z["log_metrics"],z["metric_names"])
    bad_idm=idm_failure.any(-1)
    bad_log=log_failure.any(-1)
    anchor_v2 = log[row,controls]
    responsive_ok = log >= anchor_v2[:,None]-2
    safety_ok= ~bad_idm | bad_idm[row,controls][:,None]
    choices={name:np.full(sizes,j) for j,name in enumerate(ARMS)}
    choices["oracle-logged"]=log.argmax(-1)
    choices["oracle-idm"]=idm.argmax(-1)
    choices["oracle-idm-within-2pp-logged"]=np.where(responsive_ok,idm,-np.inf).argmax(-1)
    choices["oracle-idm-no-added-severe-within-2pp-logged"]=np.where(responsive_ok&safety_ok,idm,-np.inf).argmax(-1)
    stat=bootstrap(z["sessions"])
    results={}
    for name, selected in choices.items():
        gap=idm[row,selected]-idm[row,controls]
        got_bad=bad_idm[row,selected]
        anchor_bad=bad_idm[row,controls]
        results[name]={
            "logged_v1":stat(v1[row,selected]),"logged_v2":stat(log[row,selected]),"idm_v2":stat(idm[row,selected]),
            "idm_minus_anchor":stat(gap),"logged_v2_minus_anchor":stat(log[row,selected]-anchor_v2),
            "switched_rows":int((selected!=controls).sum()),"opportunity_over_2pp_count":int((gap>2).sum()),
            "idm_severe_rate":float(got_bad.mean()),"logged_severe_rate":float(bad_log[row,selected].mean()),
            "new_idm_severe":int((got_bad & ~anchor_bad).sum()),
            "resolved_idm_severe":int((~got_bad & anchor_bad).sum()),
            "idm_severe_by_component":dict(zip(SAFETY,idm_failure[row,selected].sum(0).tolist(),strict=True))}
    return {"rows":sizes,"recordings":len(np.unique(z["sessions"])),"choices":results}


def publish(phase):
    chosen=("A","B") if phase=="pilot" else tuple(ROLES)
    data={}
    for role in chosen:
        source=verified(role,0,PILOT if phase=="pilot" else ROLES[role][1])
        data[role]=values(source)
    gate=data["B"]["choices"]["oracle-idm-within-2pp-logged"]
    passed=bool(gate["idm_minus_anchor"]["mean"]>.5 or gate["opportunity_over_2pp_count"]/data["B"]["rows"]>.075)
    result={"status":"SOURCE_ACTUAL_ACTION_OPPORTUNITY_ACCEPTED","phase":phase,"freeze":bind(ROOT/"freeze.json"),
            "prior_negative_gate":bind(OLD),"scope":"source TRAIN, single scene ordinal score without cross-frame EC",
            "opportunity_gate_passed":passed,"roles":data}
    once(ROOT/f"{phase}-opportunity.json",result)
    for key,v in data.items():
        print(key,v["rows"],v["recordings"],v["choices"]["oracle-idm-within-2pp-logged"]["idm_minus_anchor"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("pilot","complete"))
    publish(p.parse_args().phase)
