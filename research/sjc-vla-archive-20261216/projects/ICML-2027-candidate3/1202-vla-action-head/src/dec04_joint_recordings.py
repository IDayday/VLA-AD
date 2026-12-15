"""Sensitivity of the two online primary scores to their overlapping source recordings."""
import csv
import sys

import numpy as np

from navhard_recording_clusters import parents
from pack_labels import atomic_json
from residual_panel import ROOT, read, sha

sys.path.insert(0, str(ROOT/"src/native"))
import paired_native as native


OUT = ROOT/"evidence/resume-1204"
THRESHOLDS = np.array([90.7, 45.0])


def per_observation(scope):
    version = "v2.2"
    split,tokens,cases,mapping,sessions,_ = native.cohort("navtest" if scope=="TEST" else "navhard",version)
    labels = [sessions[t] for t in tokens] if mapping is None else [r["session"] for r in parents()[4]]
    score, base = [], []
    opened = OUT/"stream-agent"/scope/"opened.json"
    actual = read(opened)["results"][version]
    inputs = ((ROOT/"evidence/native/stream-api-dec04"/scope/version, "streaming", score),
              (ROOT/"evidence/native/metric-first-history-v1"/scope/version, "base", base))
    hashes = {"opened":sha(opened)}
    for directory,name,target in inputs:
        spec = native.native_rows(directory, [name], split, version, tokens)[0]
        frame = native.load_scores(spec, tokens, cases, native.score.V2_FIELDS, mapping is not None)
        values = frame.loc[tokens,"score"].to_numpy() if mapping is None else native.groups(frame,mapping,["score"])[:,0]
        target.extend(100*values)
        hashes[name] = spec["sha256"]
    np.testing.assert_allclose([np.mean(score), np.mean(base)],
        100*np.array([actual["score"],actual["comparisons"]["base"]["recording"]["score"]["IL"]]),atol=1e-10,rtol=0)
    return np.asarray(labels),np.array(score),np.array(base),hashes


def summarize(samples, point):
    return {"points":float(point), "ci95_points":np.quantile(samples,[.025,.975]).tolist()}


def main():
    seed, draws = 20261204, 20000
    regular, hard = per_observation("TEST"), per_observation("NAVHARD")
    recordings = sorted(set(regular[0]))
    shared = np.array([s in set(hard[0]) for s in recordings])
    if (len(recordings),int(shared.sum()),set(hard[0])-set(recordings)) != (44,34,set()):
        raise ValueError("Mismatch in source populations shared by the two evaluations")
    # The original estimands are means over requests and official two-stage groups.
    # Preserve them by accumulating sums and counts for each resampled recording.
    aggs = np.zeros((len(recordings),2,3))
    for i,s in enumerate(recordings):
        for j,(record,policy,base,_) in enumerate((regular,hard)):
            mask = record==s
            aggs[i,j] = [mask.sum(),policy[mask].sum(),(policy-base)[mask].sum()]
    expected = np.array([12146,225])
    np.testing.assert_array_equal(aggs.sum(axis=0)[:,0],expected)
    rng = np.random.default_rng(seed)
    selection = np.concatenate([rng.choice(np.flatnonzero(g),size=(draws,int(g.sum())),replace=True)
                                for g in (shared,~shared)],axis=1)
    weight = np.stack([(selection==i).sum(axis=1) for i in range(len(recordings))],axis=1)
    def derive(w):
        total = np.einsum("ri,ijv->rjv",w,aggs)
        if (total[:,:,0]<=0).any():
            raise ValueError("No eligible source observations remain in a replicate")
        return total[:,:,1:]/total[:,:,:1]
    point = derive(np.ones((1,len(recordings))))[0]
    boot = derive(weight)
    omitted = derive(1-np.eye(len(recordings)))
    results = {}
    for j,scope in enumerate(("navtest","navhard")):
        results[scope] = {"score":summarize(boot[:,j,0],point[j,0]),
                     "gain_vs_same_visual_head_no_memory":summarize(boot[:,j,1],point[j,1]),
                     "leave_one_out_score_range":np.array([omitted[:,j,0].min(), omitted[:,j,0].max()]).tolist(),
                     "leave_one_out_gain_range":np.array([omitted[:,j,1].min(), omitted[:,j,1].max()]).tolist(),
                     "leave_one_out_count_meeting_threshold":int((omitted[:,j,0]>=THRESHOLDS[j]).sum())}
    csv_path = OUT/"joint-recording-deletions.csv"
    tmp = csv_path.with_suffix(".tmp")
    with tmp.open("w",newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["omitted_recording","shared","navtest_requests_removed","navhard_groups_removed",
                         "navtest_score","navtest_gain","navhard_score","navhard_gain"])
        for i,record in enumerate(recordings):
            writer.writerow([record,bool(shared[i]),int(aggs[i,0,0]),int(aggs[i,1,0]),*omitted[i].ravel().tolist()])
    tmp.replace(csv_path)
    report = {"status":"PASS", "new_weights_or_hyperparameters":False, "analysis":"post hoc sensitivity",
              "estimand":"full frozen requests or official group products, weighted by counts when recordings are resampled",
              "source_recordings":44,"shared_recordings":34,"regular_only":10,"draws":draws,"seed":seed,
              "scheme":"resample 34 shared recordings in lockstep across targets and 10 NAVTEST-only recordings separately",
              "thresholds_points":THRESHOLDS.tolist(),"results":results,
              "leave_one_out_joint_meet":int((omitted[:,:,0]>=THRESHOLDS).all(axis=1).sum()),
              "leave_one_out_joint_positive_gain":int((omitted[:,:,1]>0).all(axis=1).sum()),
              "sources":{"navtest":regular[3],"navhard":hard[3],"leave_one_out":sha(csv_path)}}
    atomic_json(OUT/"joint-recording-sensitivity.json",report)
    print(results,report["leave_one_out_joint_meet"],flush=True)


if __name__=="__main__":
    main()
