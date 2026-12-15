"""Paired official recording and two-stage group statistics for one frozen family."""
import argparse
from pathlib import Path

import numpy as np

from qwen_isolated_final import (EXTRA_ARMS, FAMILIES, NATIVE_ARMS, frozen, infer_proof,
                                native_tools, root_of, sha, staged, store)


def contrast(stat,delta,recordings,protocol):
    data = {"by_source_recording":stat(delta,recordings),
            "unpaired_ineligible_units":int((~np.isfinite(delta)).sum())}
    if protocol=="navhard":
        data["by_whole_official_group"] = stat(delta,np.arange(len(delta)))
    return data


def tables(family,models,summary,values,recordings,protocol,freeze,stat):
    arms = NATIVE_ARMS if family=="native" else EXTRA_ARMS
    rosters = {arm:sorted([row for row in models if row["arm"]==arm],key=lambda row:row["seed"]) for arm in arms}
    model_scores = summary["models"]
    reps = freeze["representatives"]
    table = {}
    for arm,rows in rosters.items():
        arm_scores = [{"seed":row["seed"],"name":row["name"],**model_scores[row["name"]]} for row in rows]
        points = [row["value_pp"] for row in arm_scores]
        table[arm] = {"seed_scores":arm_scores,"frozen_representative":reps[arm],
                      "representative_score":model_scores[reps[arm]],"all_seed_mean_pp":float(np.mean(points)),
                      "all_seed_sample_sd_pp":float(np.std(points,ddof=1))}
    primary = freeze["primary_arm"]
    comparisons = {}
    shared_arrays = {}
    for arm in arms:
        if arm == primary:
            continue
        first,second = reps[primary],reps[arm]
        selected = values[first]-values[second]
        pairs,matched = [],[]
        for a,b in zip(rosters[primary],rosters[arm],strict=True):
            if a["seed"]!=b["seed"]:
                raise ValueError("Formal paired seed alignment changed")
            diff = values[a["name"]]-values[b["name"]]
            matched.append(diff)
            pairs.append({"seed":a["seed"],"pair":[a["name"],b["name"]],
                          "descriptive_difference_pp":model_scores[a["name"]]["value_pp"]-model_scores[b["name"]]["value_pp"],
                          **contrast(stat,diff,recordings,protocol)})
        average = np.stack(matched).mean(0)
        key = arm.replace("/","_")
        shared_arrays[f"{key}__selected_delta_pp"] = selected
        shared_arrays[f"{key}__same_seed_delta_pp"] = np.stack(matched)
        comparisons[arm] = {"registered_reference":arm in freeze["registered_reference_arms"],
                          "frozen_representatives":{"pair":[first,second],**contrast(stat,selected,recordings,protocol)},
                          "same_seed_pairs":pairs,"paired_seed_mean":contrast(stat,average,recordings,protocol)}
    return table,comparisons,shared_arrays


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family",choices=FAMILIES,required=True)
    p.add_argument("--root",type=Path)
    args=p.parse_args()
    family=args.family
    root=root_of(family,args.root)
    models,freeze,freeze_proof=frozen(root,family)
    bundles,archives={},{}
    for protocol in ("v1","v2","navhard"):
        split = "NAVHARD" if protocol=="navhard" else "TEST"
        binding,_ = infer_proof(root,family,split,models,freeze_proof)
        with native_tools(binding) as (_,__,report):
            summary,values,units,recordings = report.scoring_data(root,protocol,models,freeze_proof)
            arms,pairs,deltas = tables(family,models,summary,values,recordings,protocol,freeze,report.stat_unit)
        bundles[protocol] = {**summary,"by_arm":arms,"primary_vs_all_baselines":pairs,
                             "number_of_source_recordings":len(set(recordings))}
        archives[protocol] = {"units":units,"source_recordings":recordings,
                              "model_names":np.asarray(list(values)),
                              "scores_pp":np.stack(list(values.values())),**deltas}
    dest=root/"report"
    with staged(dest) as stage:
        for protocol,items in archives.items():
            with (stage/(protocol+".npz")).open("xb") as file:
                np.savez_compressed(file,**items)
        store(stage/"complete.json",{"status":"family_specific_official_recording_and_group_statistics",
              "family":family,"family_freeze_sha256":freeze_proof[family],"primary_arm":freeze["primary_arm"],
              "frozen_primary":freeze["primary"],"predeclared_reference_arms":freeze["registered_reference_arms"],
              "all_representatives":freeze["representatives"],"protocols":bundles,
              "bootstrap":{"draws":report.DRAWS,"seed":report.BOOT_SEED,"paired_dimensions":
                           ["source_recording","NavHard whole official group"],"units":"percentage_points",
                           "training_seeds_fixed":True},
              "per_unit_archives_sha256":{protocol:sha(stage/(protocol+".npz")) for protocol in archives}})
    print(f"{family}: accepted all official models and fixed within-family paired comparisons",flush=True)


if __name__=="__main__":
    main()
