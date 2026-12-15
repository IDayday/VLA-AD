"""Verify the prespecified perturbation-trained head and all its request/memory contrasts."""
from pathlib import Path
import sys
import numpy as np
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha

sys.path.insert(0,str(ROOT/"src/native"))
import paired_native as pn


def main():
    spec=ROOT/"notes/simscale-with-memory.md"
    select=ROOT/"evidence/spatial-synthetic-readouts-full-v1/selection.json"
    perturbation=ROOT/"cache/spatial-synthetic-v1/panel.json"
    training=ROOT/"cache/vlm-manifests/TRAIN.json"
    fit=[x for x in read(perturbation)["rows"] if x["part"]=="fit"]
    train={x["token"]:x["session"] for x in read(training)["rows"]}
    origins={x["origin"] for x in fit}
    recordings={x["session"] for x in fit}
    if (len(fit),len(origins),len(recordings))!=(49152,25606,96) or any(train.get(x["origin"])!=x["session"] for x in fit):
        raise ValueError("A synthetic training source does not belong to the original training split")
    model=next(x for x in read(select)["deployment"] if x["name"]=="joint-synthetic_both")
    sources={str(p.relative_to(ROOT)):sha(p) for p in (spec,select,perturbation,training)}
    if model["seeds"]!=[1202,1203,1204]:
        raise ValueError("Ensemble seed identities changed")
    for seed,loc in zip(model["seeds"],model["checkpoints"],strict=True):
        p=Path(loc)/"head.pt";receipt=read(p.parent/"PASS.json")
        if receipt["weights_sha"]!=sha(p) or receipt["identity"]["seed"]!=seed:
            raise ValueError("A trained head changed")
        sources[str(p.relative_to(ROOT))]=sha(p)
    target={}
    for scope,cohort in (("TUNE-confirmation","tune-confirmation"),("TEST","navtest"),("NAVHARD","navhard")):
        panel=ROOT/"results/augmented-memory-full-v1"/scope
        native=ROOT/"evidence/native/augmented-memory-full-v1"/scope
        inference=ROOT/"runs/augmented-memory-full-v1"/scope
        old=read(panel/"summary.json")
        if read(panel/"first-analysis.json")["registered"]!=sha(spec) or old["source"]!=sha(native/"PASS.json") or read(inference/"PASS.json")["native_outcomes_read"]:
            raise ValueError("Unregistered readout or missing native execution")
        result={}
        for version,tab in old["results"].items():
            ds,tok,cases,mapping,_,_=pn.cohort(cohort,version)
            if origins.intersection(tok):
                raise ValueError("A training parent appears in the target population")
            fields=pn.score.V1_FIELDS if version=="v1.1" else pn.score.V2_FIELDS
            ids=[f"am-{model}-{mode}" for model in ("base","joint-synthetic_both","joint-extra_real","noec-synthetic_both") for mode in ("none","request","online")]
            sel=read(native/version/"seal.json")
            refs={p["name"]:p for p in sel["policies"]}
            if sel["policy_manifest_sha256"]!=sha(inference/"policies.json"):
                raise ValueError("Native manifest and exported plans differ")
            scores={}
            for ref in pn.native_rows(native/version,ids,ds,version,tok):
                key=ref["name"]
                if refs[key]["predictions_sha256"]!=sha(Path(refs[key]["path"])):
                    raise ValueError(f"Changed command stream {key}")
                values=pn.decode(ref,tok,cases,mapping,fields)
                primary=float(values[:,fields.index("score")].mean())
                np.testing.assert_allclose(primary,tab["individual_scores"][key],rtol=0,atol=1e-13)
                scores[key]=primary
            result[version]={"scores":scores,"paired":{k:v["score"] for k,v in tab["paired"].items()},"observations":len(tok)}
        sources[str((panel/"summary.json").relative_to(ROOT))]=sha(panel/"summary.json")
        target[scope]=result
    atomic_json(ROOT/"evidence/resume-1204/augmented-history-audit.json",{"status":"PASS","synthetic_fit_rows":len(fit),
                "fit_parent_tokens":len(origins),"fit_recordings":len(recordings),"seed_ids":model["seeds"],"alpha":model["ensemble_alpha"],
                "request_beta":.005,"online_beta":.01,"source_hashes":sources,"results":target})
    print([(k,v["v2.2"]["scores"]["am-joint-synthetic_both-request"]) for k,v in target.items()],flush=True)


if __name__=="__main__":
    main()
