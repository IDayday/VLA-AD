"""Independent roster check, split audit, stratified fresh scoring and image spot checks."""
import gc
from pathlib import Path
import pandas as pd
import numpy as np
from source_data import (ROOT, BINDING, HARD_INDEX, PREVIOUS, read, write, digest, load_candidates)
from v2_collect import REC, DATA, INPUT, METRICS, validate, pin_sources
from reselect import FILENAME, OLD, TAGS, TARGETS
from check_views import inspect
from front import event


def check_sources(roster):
    sources=read(ROOT/"records/sources.json")
    assert digest(ROOT/"data/navsim.json")==sources["navsim_sha256"]
    assert len(read(ROOT/"data/navsim.json"))==102328
    assert digest(BINDING)==read(PREVIOUS/"data/navsim-summary.json")["bound_sha256"]
    binding=read(BINDING)
    parents={r["token"]:r["log_name"] for r in binding["rows"]}
    test=[binding["rows"][i] for i in binding["indices"]["TEST"]]
    logs={r[4] for r in roster}
    sessions={log.rsplit("_",2)[0] for log in logs}
    for kind,part,child,filename,log,end in roster:
        token,variant=child.split("-")
        assert kind=="simscale4" and end==11 and part==f"synthetic_reaction_pdm_v1.0-{int(variant)}"
        assert filename==f"{log}-{child}.pkl" and parents[token]==log
    overlaps={}
    for name,rows in [("NAVTEST",test),("NAVHARD",read(HARD_INDEX/"navhard-cases.json"))]:
        held={r["log_name"] for r in rows}
        if name=="NAVTEST":
            held.update(p.stem for p in Path(test[0]["raw_path"]).parent.glob("*.pkl"))
        held_sessions={log.rsplit("_",2)[0] for log in held}
        assert not logs & held and not sessions & held_sessions
        overlaps[name]=dict(logs=len(logs&held),sessions=len(sessions&held_sessions))
    return dict(logs=len(logs),sessions=len(sessions),overlap=overlaps)


def check_spots(d,items):
    from rescore import measure, scorer
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex, MultiMetricIndex
    checks={}
    def pick(name,candidates,feature="score2"):
        q=candidates[~candidates.child.isin(checks)].sort_values([feature,"child"])
        if len(q):
            checks[q.iloc[len(q)//2].child]=name
    for tag in TAGS:
        pick(tag+"_added",d[d.main.eq(tag)&d.change.eq("added")])
        pick(tag+"_retained",d[d.main.eq(tag)&d.change.eq("retained")],"jump")
    for key in ["red_violation","unknown_signal","history_comfort","new_deviation",
                "unresolved_offset","insufficient_avoidance_evidence","quota_or_diversity"]:
        pick("removed_"+key,d[d.change.eq("removed")&d.decision.eq(key)])
    for key in ["recentered","avoidance_supported"]:
        pick(key,d[d.lk_evidence.eq(key)&d.selected])
    for key in ["history_also_fails","join_only","future_also_fails"]:
        pick(key,d[d.hc_evidence.eq(key)])
    pick("active_red_clear",d[d.selected & d.tl_red.gt(0)])
    pick("near_lk_cutoff",d[d.selected & d.lk_run.eq(19)])
    pick("lk_failure_at_cutoff",d[~d.selected & d.lk_run.eq(20)])
    index=d.set_index("child")
    examples=[]
    gc.collect()
    gc.freeze()
    for child,name in checks.items():
        stored=index.loc[child]
        item=items[child]
        current=measure(item)
        for key,val in current.items():
            if key in stored and not np.isclose(stored[key],val,atol=1e-6,rtol=0):
                raise AssertionError((child,key,stored[key],val))
        rec=dict(case=name,child=child,selected=bool(stored.selected),decision=stored.decision,
                 old=bool(stored.change in ("retained","removed")),views=0,**current)
        # Separate negative controls on the same simulated path, after recording the real scores.
        # These in-memory ablations never enter the aggregate or the selection inputs.
        if name=="join_only":
            past=scorer._human_past_trajectory
            try:
                scorer._human_past_trajectory=None
                scorer._calculate_history_comfort()
                rec["control_without_history"]=float(scorer._weighted_metrics[WeightedMetricIndex.HISTORY_COMFORT,1])
            finally:
                scorer._human_past_trajectory=past
                scorer._calculate_history_comfort()
            assert rec["control_without_history"]==1 and current["hc"]==0
            assert scorer._weighted_metrics[WeightedMetricIndex.HISTORY_COMFORT,1]==0
        if name=="removed_red_violation":
            obs=scorer._observation
            prior=[obs[t]._tokens for t in range(41)]
            try:
                for t,tokens in enumerate(prior):
                    obs[t]._tokens=["masked" if k.startswith(obs.red_light_token) else k for k in tokens]
                scorer._calculate_traffic_light_compliance()
                rec["control_without_red_tokens"]=float(scorer._multi_metrics[MultiMetricIndex.TRAFFIC_LIGHT_COMPLIANCE,1])
            finally:
                for t,tokens in enumerate(prior):
                    obs[t]._tokens=tokens
                scorer._calculate_traffic_light_compliance()
            assert rec["control_without_red_tokens"]==1 and current["tlc"]==0
            assert scorer._multi_metrics[MultiMetricIndex.TRAFFIC_LIGHT_COMPLIANCE,1]==0
        if stored.selected:
            triple=[*item,float(stored.speed)]
            imgs=inspect(triple)
            assert not imgs["flags"] and imgs["images"]==20 and imgs["image_sha"]==stored.image_sha
            assert event(triple)[1]==stored.front_sha
            rec["views"]=20
        examples.append(rec)
    assert any(x["tlc"]==0 for x in examples) and any(x["hc"]==0 for x in examples)
    assert any(x["lk"]==0 and x["selected"] for x in examples)
    assert any("control_without_history" in x for x in examples)
    assert any("control_without_red_tokens" in x for x in examples)
    write(REC/"spot-checks.json",examples)
    return len(examples),sum(x["views"] for x in examples)


def main():
    summary=read(REC/"selection.json")
    replay=read(REC/"replay.json")
    scoring=read(REC/"scoring.json")
    assert summary["status"]==replay["status"]==scoring["status"]=="PASS"
    assert pin_sources()==scoring["versions"] and digest(INPUT)==scoring["inputs"]["sha"]
    assert digest(DATA/FILENAME)==summary["roster_sha256"]==replay["sha256"]
    assert digest(OLD)==summary["prior_sha256"]==read(ROOT/"records/accepted.json")["checksums"][FILENAME]
    assert digest(DATA/"scores.csv.gz")==scoring["scored_sha"]==summary["scores_sha256"]
    roster=read(DATA/FILENAME)
    sources=check_sources(roster)
    all_rows=load_candidates()
    prior={r[2] for r in read(OLD)}
    items={item[0][2]:item for item in read(INPUT)}
    table=pd.read_csv(DATA/"audit.csv.gz",keep_default_na=False,dtype={"parent":str},float_precision="round_trip")
    scores=pd.read_csv(DATA/"scores.csv.gz",float_precision="round_trip")
    validate(scores)
    assert len(items)==len(table)==147882 and table.child.tolist()==list(items)==scores.child.tolist()
    assert table[METRICS].equals(scores[METRICS])
    assert all(items[c][1]==h for c,h in zip(table.child,table.source_sha))
    new=table[table.selected]
    ids=set(new.child)
    assert new.child.tolist()==[r[2] for r in roster] and len(new)==len(ids)==65000
    assert [all_rows[i] for i in new.source_index]==roster
    assert new.main.value_counts().to_dict()==TARGETS and new.images.eq(20).all()
    assert new.parent.value_counts().max()<=2 and new.log.value_counts().max()<=650
    assert all(new[k].is_unique for k in ("fingerprint","image_sha","source_sha"))
    assert new[["nc2","dac2","ddc2","ttc2","tlc","hc"]].eq(1).all().all()
    assert new.tl_unknown.eq(0).all() and new.tl_hits.eq(0).all()
    exceptions=new[new.lk.eq(0)]
    assert (exceptions.lk_tail_max.le(.5)&exceptions.lk_tail_junctions.eq(0)&exceptions.lk_d40.le(.35)).all()
    assert set(exceptions.child)==set(pd.read_csv(DATA/"lk-exceptions.csv").child)
    assert len(ids&prior)==summary["change"]["retained"]
    changes=pd.read_csv(DATA/"changes.csv")
    assert set(changes.child)==ids^prior and changes.child.is_unique
    for cohort,subset in [("new",new),("old",table[table.child.isin(prior)])]:
        for k in METRICS:
            assert np.isclose(summary[cohort]["means"][k],subset[k].mean(),rtol=0,atol=1e-10)
    n,views=check_spots(table,items)
    files=[FILENAME,"scores.csv.gz","selected.csv","audit.csv.gz","changes.csv","lk-exceptions.csv","input.json"]
    code=["v2_inputs.py","rescore.py","v2_collect.py","v2_avoidance.py","reselect.py","v2_audit.py",
          "choose.py","source_data.py","filtering.py"]
    record=dict(status="PASS",roster_rows=len(new),sources=sources,overlap=len(ids&prior),scores=len(table),
                lk_exceptions=len(exceptions),fresh_scenes=n,decoded_images=views,seed=summary["seed"],
                checksums={p:digest(DATA/p) for p in files},code={p:digest(ROOT/"code"/p) for p in code},
                records={p:digest(REC/p) for p in ["selection.json","replay.json","scoring.json","avoidance.json",
                         "input.json","spot-checks.json"]})
    write(REC/"accepted.json",record)
    write(ROOT/"current.json",dict(
        stage="6.2.2",status="PASS",experiment="nCoC",rows=167328,
        navsim=dict(path="data/navsim.json",rows=102328,sha256=digest(ROOT/"data/navsim.json")),
        pdm=dict(path=str((DATA/FILENAME).relative_to(ROOT)),rows=len(new),sha256=digest(DATA/FILENAME)),
        evidence="v2/records/accepted.json",evidence_sha256=digest(REC/"accepted.json")))
    print("PASS",record["checksums"][FILENAME],sources,n,views)


if __name__=="__main__":
    main()
