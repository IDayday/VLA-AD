"""Recompute the headline numbers from pre-unblinding arrays and independent native returns."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


TASK = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((TASK/path).read_text())


def digest(path):
    return hashlib.sha256((TASK/path).read_bytes()).hexdigest()


def symbolic():
    root=Path("results/motion-symbolic")
    lock=read(root/"full-lock.json")["cases"]
    matrices={}
    counts={"direct":Counter(),"retimed":Counter()}
    for panel in ("blind54","crossing"):
        with np.load(TASK/"results/motion-label-transport"/panel/"verified-contacts.npz") as r:
            assert r["sat_matches_archive"].all()
            matrices[panel]={key:a for key,a in zip(r["id"],r["actual"])}
    for ident,expected in lock.items():
        f=root/"full"/(ident+".json")
        assert digest(f)==expected
        row=read(f)
        truth=matrices[row["panel"]][ident]
        for x in row["cells"]:
            if not 2<=x["a"]<=6:
                continue
            c=counts["direct" if x["a"] in (2,5) else "retimed"]
            hit=truth[x["w"],x["a"]]==1
            c.update(total=1,actual_contact=int(hit))
            if x["pred"]:
                assert (x["pred"]==1)==hit
                c.update(certified=1,certified_contact=int(hit))
            else:
                assert x["status"]=="opposed_witnesses" and set(x["witnesses"])=={"1","-1"}
                assert x["witnesses"]["1"]["geometry"]!=x["witnesses"]["-1"]["geometry"]
                c.update(opposed=1)
    assert sum(x["certified"] for x in counts.values())==467
    assert sum(x["opposed"] for x in counts.values())==223
    return {k:dict(v) for k,v in counts.items()}


def terminal_bits():
    out={}
    for label,folder in (("first5","results/world-bit-transport/qwen5"),("first26","results/world-bit-transport/mixed26"),
                         ("independent5","results/world-bit-confirm")):
        root=Path(folder)
        acceptance=read(root/"acceptance.json")
        assert acceptance["status"]=="accepted"
        rows=read(root/"label-parity.json")
        if label=="independent5":
            assert all(x["failed"] is not None and x["failed"]==x["independent_native_bit"] for x in rows)
            targets=[(x["id"],x["world"],x["canonical_action"],x["failed"]) for x in rows if x["strategy"]=="exhaustive"]
        else:
            assert all(x["exhaustive"] is not None and x["exhaustive"]==x["shared_safe_first"] for x in rows)
            targets=[(x["id"],x["world"],x["canonical_action"],x["exhaustive"]) for x in rows]
        assert len(targets)==len(set((i,w,a) for i,w,a,_ in targets))
        out[label]={"targets":len(targets),"failed":sum(y for _,_,_,y in targets),
                    "reconstructions":len({i for i,_,_,_ in targets}),
                    "at_least_one_pass_lower_bound":len({(i,a) for i,_,a,y in targets if not y}),
                    "acceptance_sha256":digest(root/"acceptance.json")}
    return out


def natural():
    out={}
    for label,folder in (("development","results/natural-risk-panel"),("confirmation","results/natural-risk-panel-confirm64")):
        root=Path(folder)
        manifest=read(root/"inputs.json")
        core=read(root/"scored-rows.json")["rows"]
        mixdoc=read(root/"mixed-menu/scored-rows.json")
        rows=mixdoc["rows"]
        assert {r["token"] for r in core}=={r["token"] for r in rows}=={r["query"]["token"] for r in manifest["cases"]}
        col=mixdoc["official_components"].index("no_at_fault_collisions")
        liable=np.asarray([r["scores_0_100"] for r in rows])[:,1:13,col]<100
        orig=np.asarray([r["official_no_fault_values"][:7] for r in core])<1
        out[label]={"scenes":len(rows),"drives":len({r["session"] for r in core}),
                    "original_family_liability":int(orig.sum()),"mixed_liability":int(liable.sum()),
                    "scenes_varying_mixed_liability":int((liable.any(1)&(~liable).any(1)).sum())}
    rng=read("results/natural-observed-prior/summary.json")["populations"]["all"]
    y=np.array([r["contact"] for r in read("results/natural-observed-prior/student-targets.json")["rows"]])
    idx=np.r_[0:7,11:23]
    assert y[:,idx].sum()==rng["true_positive"]
    out["confirm_actor"]={"targets":int(y[:,idx].size),"contacts":int(y[:,idx].sum()),
                          "heterogeneous_scenes":int((y[:,idx].any(1)&(~y[:,idx]).any(1)).sum())}
    a=read("results/natural-sparse-student/summary.json")
    b=read("results/natural-sparse-student/choices-lock.json")
    assert a["input_receipts"]["prediction_lock_sha256"]==digest("results/natural-sparse-student/choices-lock.json")
    assert b["predictions_sha256"]==digest("results/natural-sparse-student/predictions.npz")
    return out


if __name__=="__main__":
    receipt={"qwen":symbolic(),"online":terminal_bits(),"natural":natural(),
             "query_accounting_sha256":digest("results/delivery-audit/target-accounting.json"),
             "student_training_sha256":digest("results/natural-sparse-student/training.json")}
    dest=TASK/"results/delivery-audit/final-evidence.json"
    dest.write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt,indent=2))
