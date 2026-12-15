"""Estimate the matched NavHard recovery fraction from official two-stage groups."""
import sys
import numpy as np
from navhard_recording_clusters import parents
from residual_panel import ROOT,read,sha
from pack_labels import atomic_json

sys.path.insert(0,str(ROOT/"src/native"))
import paired_native as pn


def estimate(numerator,denominator,groups):
    ids,keys=np.unique(groups,return_inverse=True)
    a=np.bincount(keys,weights=numerator)
    b=np.bincount(keys,weights=denominator)
    draws=np.random.default_rng(20261202).integers(len(ids),size=(6000,len(ids)))
    den=b[draws].sum(1)
    valid=den>0
    frac=a[draws][valid].sum(1)/den[valid]
    return {"fraction":float(a.sum()/b.sum()),"interval":np.quantile(frac,[.025,.975]).tolist(),
            "units":len(ids),"positive_denominator":int(valid.sum()),"draws":6000}


def main():
    native=ROOT/"evidence/native/three-references-v1/NAVHARD/v2.2"
    original=ROOT/"results/three-references-v1/NAVHARD/summary.json"
    d=read(original)
    ds,tokens,cases,groups,_,_=pn.cohort("navhard","v2.2")
    if (len(tokens),len(groups),d["native_edges"],d["root_count"])!=(5912,225,2956,2956):
        raise ValueError("Wrong two-request branches")
    names=["base","reconstructed-common","exact-base","actual-recurrent","reconstructed-all"]
    field=pn.score.V2_FIELDS
    y={ref["name"]:pn.decode(ref,tokens,cases,groups,field)[:,field.index("score")]
       for ref in pn.native_rows(native,names,ds,"v2.2",tokens)}
    np.testing.assert_array_equal(y["exact-base"],y["actual-recurrent"])
    x=y["reconstructed-common"]-y["base"]
    z=y["actual-recurrent"]-y["base"]
    other=d["results"]["v2.2"]["individual_scores"]
    for name in names:
        np.testing.assert_allclose(y[name].mean(),other[name],atol=2e-14,rtol=0)
    rec=np.asarray([r["session"] for r in parents()[4]])
    stat=pn.contrasts([y["reconstructed-common"][:,None]],[y["reconstructed-all"][:,None]],rec,["score"],6000,20261202)["score"]
    report={"status":"PASS","scope":"NavHard two-stage","source":sha(original),"score_source":sha(native/"summary.json"),
            "group_fraction":estimate(x,z,np.arange(len(groups))),"recording_fraction":estimate(x,z,rec),
            "same_roots_minus_reconstruct_all":stat,"scores":other}
    atomic_json(ROOT/"evidence/resume-1204/navhard-common-starts.json",report)
    print(report["recording_fraction"],stat["difference"],flush=True)


if __name__=="__main__":
    main()
