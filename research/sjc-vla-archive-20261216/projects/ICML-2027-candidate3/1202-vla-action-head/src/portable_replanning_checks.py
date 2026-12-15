"""Recompute planning-memory results from the accompanying native-score arrays. Requires NumPy."""
from pathlib import Path
import hashlib
import json
import numpy as np


def two_stage_scores(rows, weights, roots, children, offsets):
    if rows.shape!=weights.shape or roots.shape!=(225,2) or offsets.shape!=(226,):
        raise ValueError("Invalid NavHard group inputs")
    if not np.array_equal(np.sort(np.concatenate((roots.ravel(),children.ravel()))),np.arange(len(rows))):
        raise ValueError("The official group map does not partition all requests")
    out = []
    for i,root in enumerate(roots):
        child = children[offsets[i]:offsets[i+1]]
        w = weights[child]
        denominator = w.sum(axis=0)
        if (denominator<=0).any() or (weights[root]<=0).any():
            raise ValueError("Missing branch weights")
        conditional = (rows[child]*w).sum(axis=0)/denominator
        out.append((rows[root]*conditional).mean(axis=0))
    return np.stack(out)


def matched(scores, recording):
    base,reconstructed,exact,issued,unflagged = scores[:,:5].T
    first,second = exact-reconstructed,issued-exact
    _,group = np.unique(recording,return_inverse=True)
    n = group.max()+1
    sample = np.random.default_rng(20261202).integers(n,size=(6000,n))
    def mass(v):
        return np.bincount(group,weights=v)
    intervals = {}
    for k,delta in (("missing_observation",first),("missing_command",second),
                    ("second_minus_first",second-first)):
        draw = sample[:2000] if k=="second_minus_first" else sample
        means = mass(delta)[draw].sum(axis=1)/mass(np.ones(len(group)))[draw].sum(axis=1)
        intervals[k] = {"points":float(100*delta.mean()),"ci95_points":(100*np.quantile(means,[.025,.975])).tolist()}
    numerator,denominator = reconstructed-base,issued-base
    total = mass(denominator)[sample].sum(axis=1)
    ok = total>0
    ratio = mass(numerator)[sample][ok].sum(axis=1)/total[ok]
    return {"observations":len(scores),"recordings":int(n),"mean_points":(scores.mean(axis=0)*100).tolist(),
            "increments":intervals,"common_start_recovery_percent":float(100*numerator.sum()/denominator.sum()),
            "recovery_ci95_percent":(100*np.quantile(ratio,[.025,.975])).tolist(),
            "positive_denominator_draws":int(ok.sum()),"root_flag_minus_unflagged_points":float(100*(reconstructed-unflagged).mean())}


def mechanistic(data):
    f = data["world4_local_maps"]
    if f.shape!=(6876,3,64) or f.max()>=64:
        raise ValueError("Unexpected finite transition table")
    exact = np.all(data["world4_unequal_comparisons"]==0,axis=1)
    state = np.broadcast_to(np.arange(64),(len(f),64))
    for edge in range(3):
        state = np.take_along_axis(f[:,edge],state,axis=1)
    alone = np.all(state==state[:,:1],axis=1)
    certified = exact & alone
    slots = data["world4_window_slots"]
    if not np.array_equal(state[certified,0],slots[certified,4]):
        raise ValueError("Certified endpoints disagree with the online policy")
    return {"audited_windows":len(f),"all_edges_exact":int(exact.sum()),"all_64_initials_same":int(certified.sum()),
            "certified_nonbase":int((certified & (state[:,0]!=slots[:,0])).sum()),
            "ordinary_three_step_matches_online_on_exact":int((exact & (slots[:,3]==slots[:,4])).sum())}


def main():
    folder = Path(__file__).resolve().parent
    manifest = json.loads((folder/"manifest.json").read_text())
    raw = folder/"native-arrays.npz"
    if hashlib.sha256(raw.read_bytes()).hexdigest()!=manifest["arrays_sha256"]:
        raise ValueError("Native arrays fail the manifest digest")
    with np.load(raw,allow_pickle=False) as z:
        hard = two_stage_scores(z["navhard_rows"],z["navhard_weights"],z["navhard_root_rows"],
                               z["navhard_child_rows"],z["navhard_child_offsets"])
        outcomes = {scope:matched(z[scope+"_rows"],z[scope+"_recording"])
                    for scope in ("confirmation","navtest")}
        outcomes["navhard"] = matched(hard,z["navhard_recording"])
        outcomes["deployed_models_points"] = {"stream_navtest_v1":float(z["navtest_v1_stream"].mean()*100),
            "stream_navtest_v2":float(z["navtest_rows"][:,5].mean()*100),
            "stream_navhard":float(hard[:,5].mean()*100),"independent_navhard":float(hard[:,6].mean()*100)}
        outcomes["public_planner_points"] = {v:(100*z["world4_"+v].mean(axis=0)).tolist() for v in ("v1","v2")}
        outcomes["public_planner_certificate"] = mechanistic(z)
    print(json.dumps(outcomes,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
