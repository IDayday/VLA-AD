"""Publish the six requested benchmark decisions with explicit policy identities and units."""
from datetime import datetime,timezone
from pathlib import Path

from pack_labels import atomic_json
from residual_panel import ROOT,read,sha


E=ROOT/"evidence/resume-1204"
TARGET=ROOT/"results/benchmark-scoreboard/current.json"


def build():
    sources={}
    def take(p):
        sources[str(p.relative_to(ROOT))]=sha(p)
        return read(p)
    original=take(TARGET.parent/"all-benchmarks.json")["benchmarks"]
    navtest=take(E/"stream-agent/TEST/opened.json")
    hard=take(E/"stream-agent/NAVHARD/opened.json")
    independent=take(E/"augmented-api/full/opened.json")
    model="frozen 2B driving VLM, three spatial heads, carried issued action, beta 0.04"
    v1=100*navtest["results"]["v1.1"]["score"];v2=100*navtest["results"]["v2.2"]["score"];h=100*hard["results"]["v2.2"]["score"]
    if (navtest["rows"],hard["rows"])!=(12146,5912):raise ValueError("Incomplete scoring population")
    strongest=max(original["NAVTEST PDMS"]["observed_max_by_input"].values(),key=lambda d:d["score"])
    rows={"NAVSIM v1 PDMS":{"threshold":93,"units":"benchmark points","same_stream_model":v1,"best_project_score":strongest["score"],
          "best_policy":strongest["policy"],"meets_requested_target":strongest["score"]>=93,"population":12146},
          "NAVSIM v2 single-stage ePDMS":{"threshold":90.7,"units":"benchmark points","score":v2,"model":model,
          "meets_requested_target":v2>=90.7,"population":12146},
          "NavHard two-stage ePDMS":{"threshold":45,"units":"benchmark points","score":h,"model":model,
          "independent_four_frame_perturbation_head":100*independent["score"],"meets_requested_target":h>=45,"requests":5912,"groups":225}}
    hug=original["HUGSIM HD-Score"];hrow={"threshold_exclusive":.45,"minimum_self_baseline_gain":.02,"units":"0 to 1",
        "early_head":{k:hug[k] for k in ("score","baseline","difference","paired_ci95")},"spatial_reconstructed":hug["four_frame_spatial"],
        "zero_shot":True,"meets_requested_target":bool(hug["passes"])}
    release=E/"hug-online/full/RELEASE.json"
    if release.exists():
        r=take(release);coverage=take(release.parent/"COVERAGE.json");a=r["all"]
        if (r["status"]!="PASS" or (a["sets"],a["clusters"],coverage["episodes"])!=(2180,81,6540)
                or r["coverage"]["sha256"]!=sha(release.parent/"COVERAGE.json")):
            raise ValueError("HUGSIM full streaming scores require all paired episodes")
        values={name:{"score":a["arm_means"][name]["hdscore"],"difference":a["paired_delta_vs_tracked"][name]["hdscore"],
             "ci95":a["paired_95ci_vs_tracked"][name]["hdscore"]} for name in ("online-001","online-004")}
        hrow["streaming"]={"coverage":2180,"episodes":6540,"spatial_base":a["arm_means"]["tracked"]["hdscore"],"online_arms":values}
        hrow["meets_requested_target"] |= any(x["score"]>.45 and x["difference"]>=.02 for x in values.values())
    else:
        proof=list((E/"hug-online/full/proof").glob("*/PASS.json"))
        hrow["streaming"]={"paired_coverage":sum(read(p)["pairs"] for p in proof),"planned":2180,"score_opened":False}
    rows["HUGSIM HD-Score"]=hrow
    a=original["AlpaSim scene score"];rows["AlpaSim scene score"]={"threshold":.60,"units":"0 to 1","same_vlm_self_baseline":a["baseline"],
        "early_head":a["score"],"paired_ci95":a["paired_ci95"],"original_episodes":a["original_episodes"],"scenarios":875,
        "zero_shot":True,"meets_requested_target":a["score"]>=.60,"expanded_spatial_evaluation":take(E/"alpa-online-observed/QUEUE-VERIFIED.json")["status"]}
    rows["NavSafe-infinity Driving Score"]={"threshold_exclusive":50,"minimum_self_baseline_gain":3,
        "zero_shot":True,"official_score":None,"status":original["NavSafe-∞ Driving Score"]["status"],
        "meets_requested_target":None,"surrogate_pilots_excluded":True}
    pcount=sum(row.get("meets_requested_target") is True for name,row in rows.items() if name!="AlpaSim scene score")
    data={"updated_utc":datetime.now(timezone.utc).isoformat(),"definitions":"user-specified preferred thresholds",
          "primary_goals_attained":pcount,"same_streaming_policy_attains_two":v2>=90.7 and h>=45.,
          "weakened_thresholds_used":False,"benchmarks":rows,"source_sha256":sources}
    atomic_json(TARGET,data)
    return data


if __name__=="__main__":
    print(build()["primary_goals_attained"],TARGET,flush=True)
