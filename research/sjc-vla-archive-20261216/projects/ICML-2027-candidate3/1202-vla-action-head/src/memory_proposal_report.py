"""Report the predeclared candidate-support screen and the exact upgrade decision."""

import argparse
from pathlib import Path

import numpy as np

from credit_inertia import identity, publish, read
from credit_inertia_agentinput_export import load_arrays, requests
from memory_proposal_screen import BETAS, K, M, METHODS, OUT, PROTOCOL_SHA256, SIZES, TASK


GATES = ("no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
         "traffic_light_compliance")


def interval(values, cluster):
    values = np.asarray(values, dtype=float) * 100
    groups, ix = np.unique(cluster, return_inverse=True)
    size = np.bincount(ix)
    total = np.bincount(ix, weights=values)
    sel = np.random.default_rng(20261202).integers(len(groups), size=(4096,len(groups)))
    sample = total[sel].sum(axis=1) / size[sel].sum(axis=1)
    return {"points":float(values.mean()), "ci95_points":np.quantile(sample,[.025,.975]).tolist(),
            "source_recordings":len(groups)}


def gather(data, pool, selected):
    if selected.ndim != 3:
        raise ValueError("Expected one actual submitted command for every scene, beta and arm")
    match = pool[:,None,None] == selected[...,None]
    if not (match.sum(-1)==1).all():
        raise ValueError("Actual selected command escaped the common M192")
    return data[np.arange(len(data))[:,None,None],match.argmax(-1)]


def metrics(scope):
    root = OUT/scope
    prediction = root/"predictions.npz"
    data = load_arrays(prediction)
    rows = requests(scope)
    token = [r["token"] for r in rows]
    cluster = np.array([r["session"] for r in rows])
    files = []
    for version in ("v1.1","v2.2"):
        path = root/f"native-{version}.npz"
        proof = read(root/f"native-{version}-PASS.json")
        decoded = load_arrays(path)
        if (proof["archive_sha256"] != identity(path) or proof["predictions_sha256"] != identity(prediction)
                or proof["status"]!="PASS" or proof["scope"]!=scope or decoded["token"].tolist()!=token
                or not np.array_equal(decoded["ids"],data["pool"])):
            raise ValueError("Native output identity or candidate menu changed")
        files.append((decoded, proof))
    v1, v2 = [decoded["values"] for decoded, _ in files]
    fields_1, fields_2 = [proof["fields"] for _, proof in files]
    a = v1[:,:,fields_1.index("score")]
    b = v2[:,:,fields_2.index("score_no_ec")]
    gates = np.prod(v2[:,:,[fields_2.index(n) for n in GATES]],axis=-1)
    mask = data["compatible"]
    has_prior = data["prior_id"]>=0
    qualified = mask & (b>=.90) & (gates==1)
    conditional = (14*b + 2*gates*mask)/16
    simultaneous = np.stack([gather(x,data["pool"],data["selected"]) for x in (a,b,conditional,mask,gates)])
    if not np.isfinite(simultaneous).all() or not has_prior.any() or data["menus"].shape != (len(rows),2,5,M):
        raise ValueError("Actual policy coverage or previous VLA reference was lost")
    for j in range(len(METHODS)):
        width = M if j==len(METHODS)-1 else K
        selected = data["selected"][:,:,j]
        available = data["menus"][:,:,j,:width]
        if (np.diff(np.sort(available,axis=-1),axis=-1)==0).any() or not np.isin(available,data["pool"]).all():
            raise ValueError("Duplicated candidate or changed fine reading support")
        if not (available==selected[...,None]).any(axis=-1).all() or (data["menus"][:,:,j,width:]!=-1).any():
            raise ValueError("Action was selected outside its actual fine reads")
    eligible = np.flatnonzero(has_prior)
    report = {"status":"PASS","scope":scope,"rows":len(rows),"source_sessions":len(set(cluster)),
              "request_logs":len({r["log_name"] for r in rows}),"source_cluster_field":"session",
              "screen_protocol_sha256":PROTOCOL_SHA256,
              "prediction_sha256":identity(prediction),
              "prior_valid":int(has_prior.sum()),"prior_missing":int((~has_prior).sum()),
              "compiled_budget":{"physical_actions_each_arm":M,"fine_actions_by_arm":dict(zip(METHODS,[K]*4+[M])),
                                 "independent_fine_calls":"each menu and seed; shared draws across identical betas"},
              "native":{k:proof for k,(_,proof) in zip(("v1.1","v2.2"),files)}}
    scores = {}
    promoted = []
    for bi,beta in enumerate(BETAS):
        results = {}
        for mi,method in enumerate(METHODS):
            p, v, c, e, g = simultaneous[:,:,bi,mi]
            pp,vv,cc,_,_ = simultaneous[:,:,bi,0]
            compare={
                "delta_conditional":interval((c-cc)[eligible],cluster[eligible]),
                "delta_v1_paired":interval((p-pp)[eligible],cluster[eligible]),
                "delta_no_ec_paired":interval((v-vv)[eligible],cluster[eligible]),
                "delta_v1_all":interval(p-pp,cluster),
                "delta_no_ec_all":interval(v-vv,cluster),
            }
            r={"v1_all":interval(p,cluster),"v2_no_ec_all":interval(v,cluster),
               "v1_prior_valid":interval(p[eligible],cluster[eligible]),
               "v2_no_ec_prior_valid":interval(v[eligible],cluster[eligible]),
               "conditional":interval(c[eligible],cluster[eligible]),
               "compatibility_rate_prior_valid":float(e[eligible].mean()),
               "native_multiplicative_gate":float(g.mean()),
               "changed_vs_post_static":int((data["selected"][:,bi,mi]!=data["selected"][:,bi,0]).sum()),
               **compare}
            if (bi==0 and 0<mi<len(METHODS)-1 and compare["delta_conditional"]["points"]>=.25
                    and compare["delta_v1_paired"]["points"]>=-.20 and compare["delta_no_ec_paired"]["points"]>=-.20):
                promoted.append(method)
            results[method]=r
        scores[str(beta)]=results
    report["actual_policies"]=scores
    report["equal_budget_promoted"]=promoted
    if scope.startswith("TRAIN"):
        max_static=conditional[:,:K].max(1)
        max_wide=conditional.max(1)
        static_quality=qualified[:,:K].any(1)
        wide_quality=qualified.any(1)
        new=has_prior & ~static_quality & wide_quality
        gain=interval((max_wide-max_static)[eligible],cluster[eligible])
        report["support"]={"static_conditional_oracle":interval(max_static[eligible],cluster[eligible]),
                           "wide_conditional_oracle":interval(max_wide[eligible],cluster[eligible]),
                           "wide_minus_static_oracle":gain,
                           "static_compatible_fraction":float(mask[eligible,:K].mean()),
                           "wide_compatible_fraction":float(mask[eligible].mean()),
                           "static_high_quality_compatible_scenes":int((has_prior & static_quality).sum()),
                           "wide_high_quality_compatible_scenes":int((has_prior & wide_quality).sum()),
                           "new_high_quality_scenes":int(new.sum()),
                           "new_high_quality_tokens":data["token"][new].tolist()}
        oracle = gain["points"]>=.30 and new.sum()>=10
        report["oracle_gate"]=bool(oracle)
        report["result"]=("ENGINEERING_ONLY" if scope=="TRAIN-fixture" else
                          "UPGRADE" if (oracle or promoted) else "STOP")
    else:
        report["result"]="DEVELOPMENT_EVALUATED"
    publish(root/"REPORT.json",report)
    if scope!="TRAIN-fixture":
        publish(TASK/"evidence"/f"memory-proposal-screen-{scope.lower()}-v1.json",report)
    print(f"{scope} proposal support: {report['result']}")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope",required=True,choices=SIZES)
    metrics(p.parse_args().scope)
