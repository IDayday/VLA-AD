"""Pair all tested four-command actors with the exact delivered A and six BC hard mean."""

import numpy as np
import pandas as pd

from anchor_explore import OLD,TASK,digest,read,unchanged
from bc_expand import bind
from offset_recovery_fourth_target import HOME,LOCK,MODES
from recording_selection import per_scene
from navhard_selector_fit import intervals

FIXED=("v1-e25-a17","six-hard-mean")


def signed(item):
    file=TASK/item["path"]
    if bind(file)!=item:
        raise ValueError("A native report or exact trajectory changed")
    return file


def report():
    from official import BINDING,HARD_MAPPING,METRICS,load_cohort,load_mapping,official_rows
    evidence=read(HOME/"accepted.json")
    registered=read(LOCK)
    if not registered["original_source_superiority_gate_failed"]:
        raise ValueError("Preserve the prior source confirmation verdict")
    delivery=read(TASK/"delivery/edge-g2-ab-six/evidence.json")["roles"]["A"]
    hard=read(OLD/"six-hard-closure/NAVTEST/accepted.json")["both_true_protocols"]["v1"]["hard"]
    native=read(OLD/"navhard-b-control-decomposition/accepted.json")["immutable_B_and_controls"][FIXED[1]]
    spec={}
    for name in MODES:
        selected=evidence["candidates"][name]
        spec[name]=(selected["v1"],selected["navhard"]["native"],selected["navhard"]["prediction"]["sha256"])
    a=delivery["NAVTEST"]["official"]["v1"]
    spec[FIXED[0]]=({"native_receipt":a["native"]["path"],"native_receipt_sha256":a["native"]["sha256"],
                    "forecast_sha256":delivery["NAVTEST"]["predictions"]["sha256"],"value":a["score"]},
                    delivery["NavHard"]["native"],delivery["NavHard"]["prediction"]["sha256"])
    spec[FIXED[1]]=(hard,native["native"],native["forecast_sha256"])
    aliases={k:read(HOME/k/"exports.json")["aliases"] for k in ("TEST","NAVHARD")}
    worlds=load_cohort(BINDING.read_bytes(),"NAVHARD")
    groups=load_mapping(HARD_MAPPING.read_bytes(),worlds,worlds)
    forecasts={}
    native_arrays={}
    authorities={}
    hard_log=None
    # NAVSIM v1 emits per-token scores without log_name. Bind its unchanged token
    # order to the fully verified same-split v2 recording keys.
    nav_log_path=TASK/"runtime/edge-external/proposal-ensemble-exact-cpu/official/TEST/native-v2/complete.json"
    comparison_source=read(nav_log_path)
    if (comparison_source["scenes"],comparison_source["protocol"],comparison_source["full_split_covered"])!=(12146,"v2",True):
        raise ValueError("The common official NAVTEST recording manifest is unavailable")
    nav_log=per_scene(nav_log_path.parent,comparison_source,"proposal-ensemble-se2-mean").log_name
    for name,(nav,reactive,reactive_forecast) in spec.items():
        v1=signed({"path":nav["native_receipt"],"sha256":nav["native_receipt_sha256"]})
        native_nav=read(v1)
        nav_alias=aliases["TEST"].get(name,name)
        if ((native_nav["scenes"],native_nav["protocol"],native_nav["full_split_covered"])!=(12146,"v1",True)
                or native_nav["predictions"][nav_alias]["sha256"]!=nav["forecast_sha256"]):
            raise ValueError("Native v1 comparison uses different full current observations")
        value=per_scene(v1.parent,native_nav,nav_alias)
        if not value.index.equals(nav_log.index):
            raise ValueError("Mismatched official NAVTEST recordings")
        forecasts[name]=100*value.score.to_numpy()
        trajectory=signed(reactive)
        current=read(trajectory)
        hard_alias=aliases["NAVHARD"].get(name,name)
        if ((current["scenes"],current["groups"],current["hard_mapping_sha256"],current["binding_sha256"])!=
             (5912,225,digest(HARD_MAPPING),digest(BINDING)) or not current["full_split_covered"]
             or current["predictions"][hard_alias]["sha256"]!=reactive_forecast):
            raise ValueError("Native reactive comparison uses different actual requests")
        native_arrays[name]=100*official_rows(trajectory.parent,current,hard_alias,set(worlds),groups)
        log=pd.read_csv(trajectory.parent/hard_alias/"per-scene.csv.gz",dtype={"token":str},
                        usecols=["token","log_name"]).set_index("token").log_name
        key=np.asarray([log.loc[one].rsplit("_",2)[0] for one,_ in groups])
        if hard_log is not None and not np.array_equal(key,hard_log):
            raise ValueError("Mismatched effective recording pairing in NavHard")
        hard_log=key
        authorities[name]={"v1":nav,"NavHard_receipt":reactive,"NavHard_forecast_sha256":reactive_forecast,
                           "NavHard":{k:current["models"][hard_alias][k] for k in METRICS}}
    nav_log=nav_log.str.rsplit("_",n=2).str[0].to_numpy()
    if (len(set(nav_log)),len(set(hard_log)))!=(44,34):
        raise ValueError("Different official recording coverage")
    repeated=[]
    for arm in MODES:
        repeated.extend((arm,ref) for ref in FIXED)
    repeated.append(MODES)
    stats={}
    for a,b in repeated:
        d=native_arrays[a]-native_arrays[b]
        stats[a+" minus "+b]={"NAVTEST_v1":intervals(forecasts[a]-forecasts[b],nav_log),
                              "NavHard":{k:intervals(d[:,i],hard_log) for i,k in enumerate(METRICS)}}
    unchanged(HOME/"fixed-paired.json",{"native_authority":bind(HOME/"accepted.json"),"actual_evaluations":authorities,
              "native_pairwise_results":stats,"navtest":{"requests":12146,"recordings":44,"recording_labels_receipt":bind(nav_log_path)},
              "navhard":{"requests":5912,"groups":225,"recordings":34},
              "original_native_teacher_superiority_source_gate_failed":True,
              "deployment_candidate_if_original_v1_and_NavHard_thresholds_met":evidence["selected_for_A"]})
    print({k:(y["v1"]["value"],y["NavHard"]["value"]) for k,y in authorities.items()},flush=True)


if __name__=="__main__":
    report()
