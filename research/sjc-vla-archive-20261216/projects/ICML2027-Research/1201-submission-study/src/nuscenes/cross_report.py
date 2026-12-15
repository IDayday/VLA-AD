"""Compare before/after menus by reconstruction; directly reuse the original eight columns."""

import argparse
from collections import defaultdict

import numpy as np
from scipy.stats import beta

from cross_hug import HUG, MANIFEST, XOUT
from data import PACKAGE, read, save, sha


def per_scene(row):
    ident=row["id"]
    source=PACKAGE/"results/hug"/row["split"]/(ident+".json")
    extra=XOUT/"six-world"/(ident+".json")
    raw15=XOUT/"actions"/(ident+".json")
    baseline=read(source)
    extra_result=read(extra)
    if baseline["worlds"]!=extra_result["worlds"] or baseline["group"]!=row["group"]:
        raise ValueError(f"Invalid common world scoring for {ident}")
    old=np.array(baseline["methods"]["exhaustive"]["values"])[:,baseline["alias"]]
    new=np.array(extra_result["values"])
    assert old.shape==(6,8) and new.shape==(6,2)
    pass_matrix=~np.c_[old,new].astype(bool)
    qwen=read(HUG/"candidates"/(ident+".json"))
    ap=read(raw15)
    assert qwen["factual_history"]==ap["world"]==row["factual_history"]
    trajectories=np.array([np.asarray(a["native"])[:40,:2] for a in qwen["actions"]]
                          +[np.asarray(a["native_trajectory_forward_left_yaw"])[:40,:2] for a in ap["actions"]])
    pairdist=np.linalg.norm(trajectories[:,None]-trajectories[None,:],axis=-1).mean(axis=-1)
    from world_pair_physics import rollout_ego
    from hug_geometry import actual_box_geometry
    from hug_truth import world_tracks
    physical=read(HUG/"physical"/(ident+".json"))
    state=physical["ego_states_prefix"][-1]
    box=state["ego_box"]
    initial=np.array([*box[:2],box[6],state["ego_velo"],physical["steering"]])
    with np.load(HUG/"controls"/(ident+".npz"),allow_pickle=False) as pack:
        qwen_ego=pack["world_poses"]
    alpa_ego=np.stack([rollout_ego(initial,np.asarray(ctrl)) for ctrl in extra_result["controls"]])
    predicted=world_tracks(physical,(row["initial_speed"]*np.arange(17)*.25)[None,:])
    _,margins=actual_box_geometry(np.concatenate([qwen_ego,alpa_ego]),predicted)
    clearance=margins[0,:,1:].min(axis=1)
    policies={}
    for n in (8,10):
        policies[str(n)]={"medoid":int(np.argmin(pairdist[:n,:n].mean(axis=1))),
            "progress":int(np.argmax(trajectories[:n,-1,0])),
            "shortest_progress":int(np.argmin(trajectories[:n,-1,0])),
            "nominal_front_clearance":int(np.argmax(clearance[:n]))}
    return {"id":ident,"group":row["group"],"dataset":row["dataset"],"old_1p5_group":row["old_1p5_group"],
            "pass":pass_matrix.astype(int).tolist(),"medoid":int(np.argmin(pairdist.mean(axis=1))),
            "menu_selection":policies,"nominal_min_sat_margin_m":clearance.tolist(),
            "qwen_acquisition_tables_agree_with_native":baseline["all_tables_agree"],
            "additional_whitebox_matches_native":extra_result["all_white_match"],
            "progress":int(np.argmax(trajectories[:,-1,0])),"qwen_source_sha256":sha(source),
            "new_source_sha256":sha(extra),"qwen_max_mean_difference_m":float(pairdist[:8,:8].max()),
            "combined_max_mean_difference_m":float(pairdist.max())}


def compare(case,fixed):
    passed=np.array(case["pass"],dtype=bool)
    old=passed[:,:8].any(axis=1)
    combined=passed.any(axis=1)
    extra=~old & combined
    actual={}
    for choice,small in case["menu_selection"]["8"].items():
        big=case["menu_selection"]["10"][choice]
        a,b=passed[:,small],passed[:,big]
        actual.update({f"{choice}_qwen_pass":int(a.sum()),f"{choice}_cross_pass":int(b.sum()),
                       f"{choice}_rescued":int((~a & b).sum()),f"{choice}_new_failures":int((a & ~b).sum()),
                       f"{choice}_net_improved_reconstruction":int(b.sum()>a.sum()),
                       f"{choice}_selected_new_family":int(big>=8)})
    return {"id":case["id"],"group":case["group"],"dataset":case["dataset"],**actual,
            "newly_rescued_worlds":int(extra.sum()),"newly_rescued_reconstruction":int(extra.any()),
            "qwen_first_pass":int(passed[:,0].sum()),"alpa_first_pass":int(passed[:,8].sum()),
            "best_fixed_pass":int(passed[:,fixed].sum()),"medoid_pass":int(passed[:,case["medoid"]].sum()),
            "progress_pass":int(passed[:,case["progress"]].sum()),"qwen_oracle_pass":int(old.sum()),
            "combined_oracle_pass":int(combined.sum()),"qwen_first_fail_rescuable":int((~passed[:,0] & combined).sum()),
            "has_action_safe_in_all_worlds_qwen":int(passed[:,:8].all(axis=0).any()),
            "has_action_safe_in_all_worlds_combined":int(passed.all(axis=0).any())}


def summarize(raw,fixed):
    rows=[compare(case,fixed) for case in raw]
    n=len(rows)
    strata=defaultdict(list)
    for row in rows:
        strata[row["dataset"]].append(row["newly_rescued_reconstruction"])
    rng=np.random.default_rng(12012026)
    boot=np.zeros(20000)
    for name in sorted(strata):
        values=np.asarray(strata[name])
        boot+=values[rng.integers(0,len(values),size=(len(boot),len(values)))].sum(axis=1)/n
    sums={k:sum(x[k] for x in rows) for k in rows[0] if k not in ("id","group","dataset")}
    successes=sums["newly_rescued_reconstruction"]
    upper=1. if successes==n else float(beta.ppf(.95,successes+1,n-successes))
    return {"reconstructions":n,"worlds":6*n,"strata":{s:len(v) for s,v in strata.items()},
            "counts":sums,"primary_paired_stratified_bootstrap_95":np.quantile(boot,[.025,.975]).tolist(),
            "primary_fraction":successes/n,"one_sided_95_binomial_upper":upper,"cases":rows}


def main(split):
    roster=read(MANIFEST)["rows"]
    development=[per_scene(r) for r in roster if r["split"]=="development"]
    fixed=int(np.argmax(np.array([c["pass"] for c in development]).sum(axis=(0,1))))
    selection=XOUT/"fixed-slot.json"
    save(selection,{"fixed_slot":fixed,"manifest_sha256":sha(MANIFEST),
        "development_receipts":[[d["qwen_source_sha256"],d["new_source_sha256"]] for d in development]})
    raw=development if split=="development" else [per_scene(r) for r in roster if r["split"]==split]
    result={"fixed_slot_receipt_sha256":sha(selection),"all":summarize(raw,fixed),
            "not_previously_used_for_alpa15":summarize([r for r in raw if not r["old_1p5_group"]],fixed),
            "per_scene_tables":raw}
    save(XOUT/(split+"-comparison.json"),result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=("development","confirmation"))
    main(p.parse_args().split)
