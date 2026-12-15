"""Bind all ten preregistered reference/epsilon combinations to native actual results."""

import pandas as pd
import numpy as np

from anchor_explore import TASK,digest,read,unchanged,validated_score
from bc_expand import bind
from navhard_anchor_factorial import LOCK,ROOT,RULES,SPLITS
from navhard_selector_fit import intervals
from recording_selection import per_scene


def summary():
    from official import BINDING,HARD_MAPPING,METRICS,load_cohort,load_mapping,official_rows

    freeze=read(LOCK)
    worlds=load_cohort(BINDING.read_bytes(),"NAVHARD")
    groups=load_mapping(HARD_MAPPING.read_bytes(),worlds,worlds)
    report={}
    compare={}
    log_names=None
    for split,protocol in SPLITS.items():
        base=ROOT/split
        accepted=read(base/"exports.json")
        original=freeze["initial_existing_endpoints"][split]
        if accepted["signed_family"]!=bind(LOCK) or set(accepted["aliases"])!=set(RULES):
            raise ValueError("Target results do not bind the full preregistered factorial")
        for canonical,arm in accepted["aliases"].items():
            fp=accepted["unique"][arm]
            if arm in original:
                path=TASK/original[arm]["native"]["path"]
                key=original[arm]["original_name"]
                if bind(path)!=original[arm]["native"]:
                    raise ValueError("Earlier exact reusable endpoint evidence changed")
            else:
                path=base/(protocol+"-"+arm.split("-")[0])/"complete.json"
                key=arm
            current=read(path)
            if current["predictions"][key]["sha256"]!=fp["sha256"] or not current["full_split_covered"]:
                raise ValueError("Native receipt does not match branch output")
            x=report.setdefault(canonical,{"readout":RULES[canonical]})
            if split=="TEST":
                proof=validated_score(path,key,fp["sha256"],"v1")
                x["v1"]={**proof,"forecast":fp,"alias":arm,"official_name":key}
            else:
                if (current["scenes"],current["groups"],current["hard_mapping_sha256"],current["binding_sha256"])!=(
                        5912,225,digest(HARD_MAPPING),digest(BINDING)):
                    raise ValueError("Unexpected NavHard requested population")
                raw=100*official_rows(path.parent,current,key,set(worlds),groups)
                p=pd.read_csv(path.parent/key/"per-scene.csv.gz",dtype={"token":str},usecols=["token","log_name"]).set_index("token").log_name
                frame=np.asarray([p[k].rsplit("_",2)[0] for k,_ in groups])
                if log_names is not None and not np.array_equal(log_names,frame):
                    raise ValueError("NavHard recording pairing changed for a factor")
                log_names=frame
                compare[canonical]=raw
                x["navhard"]={"native":bind(path),"forecast":fp,"alias":arm,"official_name":key,
                              "scenes":5912,"groups":225,
                              "scores":{k:current["models"][key][k] for k in METRICS}}
    if len(set(log_names))!=34:
        raise ValueError("Different recording coverage")
    ranking=[]
    for name,value in report.items():
        value["qualifies_for_A"]=value["v1"]["value"]>=94 and value["navhard"]["scores"]["value"]>=45
        value["paired_navhard_vs_six_BC_hard"]={k:intervals(compare[name][:,i]-compare["e80-d000"][:,i],log_names)
                                              for i,k in enumerate(METRICS)}
        if value["qualifies_for_A"]:
            ranking.append((value["navhard"]["scores"]["value"],value["v1"]["value"],name))
    common={p:len({entry[p]["forecast"]["sha256"] for entry in report.values()}) for p in ("v1","navhard")}
    unchanged(ROOT/"accepted.json",{"registered":bind(LOCK),"tested_semantic_count":len(report),"distinct_whole_proposals":common,
              "uses_target_attempts_for_global_selection":True,"native_forecasts_by_rule":report,"recordings":34,
              "selected_for_A":max(ranking)[-1] if ranking else None})
    print({k:(v["v1"]["value"],v["navhard"]["scores"]["value"]) for k,v in report.items()},ranking,flush=True)


if __name__=="__main__":
    summary()
