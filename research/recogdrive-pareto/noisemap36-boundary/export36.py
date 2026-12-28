"""Additive per-log counters only. No policy comparison, ranking, or confidence intervals."""
import sys
import numpy as np
from panel36 import read, task_rows, private_row, root
from events36 import METRIC_KEYS
from couple36 import ARMS, TARGETS


def counters(f):
    out = {k:f["pair_"+k] for k in METRIC_KEYS}
    scores = f["scores"]
    pred,truth = f["pred"],f["truth"]
    physical = f["used"].astype(bool)
    active, usable = f["live"].astype(bool), f["usable"].astype(bool)
    event = out["event_known"].astype(bool)
    valid = physical & usable & event
    fixed = physical & usable & ~event
    model = np.broadcast_to(np.asarray([a in TARGETS for a in ARMS])[:,None],active.shape)
    q = np.broadcast_to(np.asarray([a=="Q" for a in ARMS])[:,None],active.shape)
    du = pred[...,1]-pred[...,0]
    dy = truth[...,1]-truth[...,0]
    tested = valid & (np.abs(du)>1e-6)
    assess = fixed & (np.abs(du)>1e-6)
    s = scores[...,0]
    p = f["pilot_scores"]
    out.update(fixed_n=fixed, fixed_d2=fixed*dy**2, fixed_pred_d2=fixed*du**2,
        fixed_all_d2=(~event)*dy**2, fixed_dir_n=assess, fixed_dir_ok=assess & (du*dy>0),
        fixed_gamma_sum=fixed*model*f["gamma"], fixed_gamma_cap=fixed & model & (f["gamma"]>=1.),
        pilot_fault=event*f["pilot_fault"], final_clip_dims=(np.abs(f["chain"][...,-1,:,:])>=float(f["final_clip"])).sum((-1,-2,-3)),
        pairs=np.ones_like(s[...,0]), no_event=1-out["event_known"],
        active=active, proxy_usable=usable, projection=physical,
        gain_abs=active*np.abs(f["gain"]), slope_abs=physical*np.abs(f["s"]),
        pred_eval=valid, pred_d2=valid*du**2, measured_d2=valid*dy**2,
        dir_n=tested, dir_ok=tested & (du*dy>0), margin_abs_error=valid*np.abs(pred-truth).sum(-1),
        pred_cross=valid & (pred.max(-1)>0) & (pred.min(-1)<0),
        pred_and_geo=valid & (pred.max(-1)>0) & (pred.min(-1)<0) & (out["geo_flip"]>0),
        geo_in_proxy=valid & (out["geo_flip"]>0), gamma_sum=valid*model*f["gamma"],
        gamma_cap=valid & model & (f["gamma"]>=1.), band_mass2=q*valid*2*f["k"],
        band_nonempty=q & valid & (f["k"]>0), event_all_d2=(out["margin_delta_m"]**2),
        reward_gap=np.abs(s[...,0]-s[...,1]), zero=(s==0).sum(-1), high=(s>=.90).sum(-1),
        candidate_F=scores[...,7].sum(-1), same_execution=(scores[...,8]==scores[...,8][...,0,None]).all(-1),
        same_request_execution=(scores[...,8]==f["requests"].reshape(1,4,2)).all(-1))
    # Four pair slots per scene. Keep scene counts separate from pair denominators.
    scene = dict(scenes=np.ones(len(ARMS)),any_event=out["event_known"].any(-1),
                 any_strict=out["strict05"].any(-1),any_effective=out["effective05"].any(-1),
                 pilot_sum=np.full(len(ARMS),p[:,0].sum()), pilot_F=np.full(len(ARMS),p[:,7].sum()),
                 score16=s.sum((1,2))+p[:,0].sum(), f16=scores[...,7].sum((1,2))+p[:,7].sum(),
                 pilot_zero=np.full(len(ARMS),(p[:,0]==0).sum()),
                 best16=np.maximum(p[:,0].max(),s.max((1,2))))
    # Only a fixed set of numeric fields and fixed shapes can reach the exporter.
    data={k:np.asarray(v,dtype=float).sum(-1) for k,v in out.items()}
    data.update(scene)
    if any(np.shape(v)!=(len(ARMS),) or not np.isfinite(v).all() for v in data.values()):
        raise ValueError("unexpected aggregate shape")
    return data


def export(model,part,shard):
    from engine34 import put
    rr,logs=task_rows(read(),part,shard)
    groups={}
    dur=0.
    for i,log in zip(rr,logs):
        with np.load(private_row(model,int(i)),allow_pickle=False) as f:
            metrics=counters(f)
            dur+=float(f["tail_seconds"])
        total=groups.setdefault(int(log),{})
        for k,v in metrics.items():
            total[k]=total.get(k,0.)+v
    label=f"{model}-{part}-{shard}"
    put(root()/"public/counts"/(label+".json.gz"),
        dict(schema="r36-v1",arms=ARMS,part=part,shard=shard,model=model,rows=len(rr),
             scored=len(rr)*(8+8*len(ARMS)),logical=len(rr)*16*len(ARMS),tail_seconds=dur,
             by_log=[dict(group=g,sums={k:v.tolist() for k,v in sums.items()})
                     for g,sums in sorted(groups.items())]))


if __name__=="__main__":
    export(sys.argv[1],sys.argv[2],int(sys.argv[3]))
