"""Stable teacher selection without feedback from any benchmark model scores."""
import argparse
import json
from hashlib import sha256
import numpy as np
import pandas as pd
from source_data import ROOT, digest, read, write, load_candidates, SEED
from choose import TAGS, TARGETS, COLUMNS, enriched, summarize, select, validate
from v2_collect import V, DATA, REC, BOUND, METRICS, INPUT, validate as validate_scores

FILENAME="simscale-pdm-65k.json"
OLD=ROOT/"data"/FILENAME
EVIDENCE=REC/"avoidance.json"
REDO=DATA/"scores.csv.gz"


def gate(d):
    # Do not infer a missing traffic signal from the absence of an occupied polygon.
    d["light_evidence"]=np.select([d.tl_hits.gt(0),d.tl_unknown.gt(0),d.tl_red.gt(0),d.tl_route.gt(0),
                                  d.tl_frames.gt(0)],
                        ["red_violation","unknown_on_crossed_connector","red_on_route","known_nonred_on_route",
                         "offroute_only"],default="no_status_observed")
    d["hc_evidence"]=np.select([d.hc.eq(1),d.future_flags.ne(0),d.hist_flags.eq(0)],
                               ["pass","future_also_fails","join_only"],default="history_also_fails")
    # The last second must be continuously in a lane and settle near its center.
    tail=(d.lk_tail_junctions.eq(0)&d.lk_tail_max.le(.5)&d.lk_tail_mean.le(.35)&d.lk_d40.le(.35)
          &d.lk_tail_range.le(.30)&d.yaw4.abs().le(5)&d.margin4.ge(.15)&d.length.ge(5))
    incoming=(d.lk_first_junction.eq(0)&d.lk_d0.gt(.5)&d.lk_peak.le(2)&d.corrected
              &(d.lk_d0-d.lk_d40).ge(.4)&d.lk_peak.le(d.lk_d0+.4))
    avoidance=((d.object_gap.le(1)|d.cross_traffic|d.close_side)&d.lk_d0.le(.5)
               &d.lk_first_junction.eq(0)&d.lk_peak.le(1.5)&(d.lk_peak-d.lk_d40).ge(.4)
               &d.tag_obstacle&d.turn.gt(3)&d.margin_gain.ge(-.3))
    d["lk_evidence"]=np.select([d.lk.eq(1),tail&incoming,tail&avoidance,d.lk_d0.le(.5)],
                         ["pass","recentered","avoidance_proxy","new_deviation"],default="unresolved_offset")
    d["v2_gate"]=np.select([d.tlc.lt(1),d.tl_unknown.gt(0),d.nc2.lt(1),d.dac2.lt(1),d.ddc2.lt(1),
                            d.ttc2.lt(1),d.hc.lt(1),d.lk_evidence.eq("new_deviation"),
                            d.lk_evidence.eq("unresolved_offset"),~d[COLUMNS].any(axis=1)],
                           ["red_violation","unknown_signal","collision","offroad","wrong_direction","ttc",
                            "history_comfort","new_deviation","unresolved_offset","outside_tags"],default="pass")
    d["eligible"]=d.v2_gate.eq("pass")
    return d


def inputs():
    report=read(REC/"scoring.json")
    assert report["status"]=="PASS" and report["scored_sha"]==digest(REDO)
    assert digest(ROOT/"work/qualified.pkl")==read(BOUND)["qualified"]
    d=enriched()
    scores=pd.read_csv(REDO,float_precision="round_trip")
    validate_scores(scores)
    assert scores.child.to_list()==d.loc[d.quality_ok,"child"].tolist()
    assert len(scores)==147882
    out=gate(d[d.quality_ok].join(scores.set_index("child"),on="child",validate="1:1").reset_index(names="source_index"))
    return out


def apply_evidence(d):
    receipt=read(EVIDENCE)
    assert receipt["scores"]==digest(REDO)
    candidates=d.lk_evidence.eq("avoidance_proxy") & d.eligible
    evidence=receipt["cases"]
    assert set(d.loc[candidates,"child"])==set(evidence)
    d["avoid_steps"]=d.child.map({k:v["improved_frames"] for k,v in evidence.items()}).fillna(0).astype(int)
    ok=candidates & d.avoid_steps.ge(3)
    d.loc[ok,"lk_evidence"]="avoidance_supported"
    d.loc[candidates&~ok,"v2_gate"]="insufficient_avoidance_evidence"
    d["eligible"]=d.v2_gate.eq("pass")
    assert d.loc[d.eligible,"lk_evidence"].isin(["pass","recentered","avoidance_supported"]).all()
    # Preserve the prior conditional difficulty ranking and transition penalties.
    # Reduce preference for prolonged excursions close to the 20-step LK cutoff.
    d["lk_cost"]=.10*d.lk.eq(0)+.04*((d.lk_run-12)/8).clip(0,1)
    d["v2_bonus"]=.20*((d.score2-.80)/.20).clip(0,1)-d.lk_cost
    d["bonus"]+=d.v2_bonus
    d["merit"]=d.best+d.bonus
    return d


def metrics(q):
    counts={k:int(q[k].lt(1).sum()) for k in ["nc2","dac2","ddc2","tlc","ttc2","lk","hc"]}
    return dict(**summarize(q),failures=counts,means=q[METRICS].mean().to_dict(),
        above5_rate=float(q.fast.mean()),risk=int(q.risk.sum()),near_exit=int(q.near_exit.sum()),
        corrected=int(q.corrected.sum()),any_recovery=int(q.tag_recovery.sum()),
        jump_count=int(q.jump.gt(3).sum()),routes_red=int(q.tl_red.gt(0).sum()),
        route_unknown=int(q.tl_unknown.gt(0).sum()),routes_known=int(q.tl_route.gt(0).sum()),
        light_evidence=q.light_evidence.value_counts().to_dict(),hc_evidence=q.hc_evidence.value_counts().to_dict(),
        lk_evidence=q.lk_evidence.value_counts().to_dict(),labels=q[COLUMNS].sum().to_dict(),
        main=q.main.value_counts().to_dict(),gates=q.v2_gate.value_counts().to_dict(),
        fast_recovery=int((q.fast & q.tag_recovery).sum()),late_offset=float(q.lk_d40.mean()),
        parents_per_size=q.parent.value_counts().value_counts().to_dict(),
        single_correction=int(q.single_correction.sum()),partitions=q.partition.value_counts().to_dict())


def compare(d,capacity):
    new=validate(d)
    assert new.v2_gate.eq("pass").all() and new.log.value_counts().max()<=650
    assert new[["nc2","dac2","ddc2","ttc2","tlc","hc"]].eq(1).all().all()
    assert new.tl_unknown.eq(0).all() and new.source_index.is_monotonic_increasing
    assert new.loc[new.lk.eq(0),"lk_evidence"].isin(["recentered","avoidance_supported"]).all()
    assert new.loc[new.lk.eq(0),"lk_tail_max"].le(.5).all()
    # Old roster is loaded only after ranking and quota allocation.
    assert digest(OLD)==read(BOUND)["old"]
    prior=pd.read_csv(ROOT/"data/selected.csv",usecols=["child","main"]).set_index("child")
    assert prior.index.tolist()==[r[2] for r in read(OLD)]
    d["old_main"]=d.child.map(prior.main).fillna("")
    d["old"]=d.old_main.ne("")
    old=d.loc[d.old].copy()
    old["main"]=old.old_main
    assert old.main.value_counts().to_dict()==TARGETS and len(old)==65000
    assert len(d[d.selected & d.old])==len(new)-len(d[d.selected & ~d.old])
    d["change"]=np.select([d.selected & d.old,d.selected,d.old],["retained","added","removed"],default="neither")
    d["decision"]=np.select([~d.eligible,d.selected],[d.v2_gate,"selected"],default="quota_or_diversity")
    exception=new[new.lk.eq(0)]
    hazards=new[new.main.eq("obstacle")]
    stats=dict(status="PASS",seed=SEED,fast_capacity=capacity,all=metrics(d),qualified=metrics(d[d.eligible]),
        old=metrics(old),new=metrics(new),by_class={k:metrics(new[new.main==k]) for k in TAGS},
        original_by_class={k:metrics(old[old.main==k]) for k in TAGS},
        change=d.change.value_counts().to_dict(),decisions=d.decision.value_counts().to_dict(),
        removed_reasons=d.loc[d.change.eq("removed"),"decision"].value_counts().to_dict(),
        primary_recovery_corrected=int(new[new.main.eq("recovery")].corrected.sum()),
        cone_barrier=int(hazards.cone_gap.le(2.5).sum()),stationary=int(hazards.static_gap.le(2.5).sum()),
        exceptions=dict(n=len(exception),counts=exception.lk_evidence.value_counts().to_dict(),
                        peak_tail=float(exception.lk_tail_max.max()) if len(exception) else None,
                        max_end=float(exception.lk_d40.max()) if len(exception) else None),
        scores_sha256=digest(REDO),prior_sha256=digest(OLD))
    return stats

def publish(d,stats,verify):
    rows=load_candidates()
    new=d.loc[d.selected]
    roster=[rows[i] for i in new.source_index]
    assert [r[2] for r in roster]==new.child.tolist()
    assert all(r[4]==log and r[5]==11 for r,log in zip(roster,new.log,strict=True))
    signature=sha256((json.dumps(roster,separators=(",",":"))+"\n").encode()).hexdigest()
    stats.update(roster_sha256=signature)
    target=DATA/FILENAME
    print(json.dumps({k:stats[k] for k in ["change","removed_reasons","exceptions"]}),flush=True)
    print(signature,new[METRICS].mean(),flush=True)
    if verify:
        assert read(target)==roster and digest(target)==signature
        assert json.loads(json.dumps(stats))==read(REC/"selection.json")
        current=pd.read_csv(DATA/"selected.csv",usecols=["child","main","source_sha","image_sha"])
        assert all(current[k].tolist()==new[k].tolist() for k in current.columns)
        write(REC/"replay.json",dict(status="PASS",sha256=signature,rows=len(roster),
            identical_order=True,identical_main=True,identical_stats=True,identical_sources=True))
        return
    write(target,roster)
    assert digest(target)==signature
    columns=["child","parent","log","partition","main","change","old_main","speed","steer","score",
             "jump","quality","single_correction","lat0","lat4","yaw0","yaw4","margin0","margin4","exit_time",
             "image_sha","source_sha","corrected",*COLUMNS,*METRICS,"lk_evidence","lk_run","lk_d0","lk_d40",
             "lk_tail_max","lk_tail_mean","lk_tail_range","avoid_steps","hc_evidence","light_evidence",
             "tl_route","tl_red","tl_unknown","v2_bonus"]
    new[columns].to_csv(DATA/"selected.csv",index=False)
    d.loc[d.change.isin(["added","removed"]),columns+["decision"]].to_csv(DATA/"changes.csv",index=False)
    d.loc[d.selected & d.lk.eq(0),columns].to_csv(DATA/"lk-exceptions.csv",index=False)
    d[columns+["source_index","eligible","selected","v2_gate","decision","hist_flags","future_flags","hc_flags",
               "lk_peak","lk_tail_junctions","lk_first_junction","tl_frames","tl_hits","tl_controlled","merit",
               "risk","near_exit","pressure","gain","fast","fingerprint","tie","bonus","front_sha","images",
               *["rank_"+k for k in TAGS]]].to_csv(DATA/"audit.csv.gz",index=False,
                                        compression=dict(method="gzip",compresslevel=2,mtime=0))
    write(REC/"selection.json",stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    frame=apply_evidence(inputs())
    capacity=select(frame)
    stats=compare(frame,capacity)
    publish(frame,stats,args.verify)
