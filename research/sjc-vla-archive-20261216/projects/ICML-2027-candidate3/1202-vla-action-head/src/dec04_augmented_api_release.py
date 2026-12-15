"""Release full independent requests only after cross-device gate and original native scoring."""
import argparse
from pathlib import Path
import subprocess
import sys
import numpy as np
from dec04_augmented_agent_eval import OUT,REFERENCE
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from navhard_recording_clusters import parents


def gate():
    p=OUT/"gate/PASS.json"
    d=read(p)
    if (d["status"],d["scope"],d["model"],d["comparison"])!=(
            "PASS","gate",sha(ROOT/"src/augmented_driving_agent.py"),sha(REFERENCE)) or d["calls"]!=2*d["requests"] or d["requests"]<48:
        raise ValueError("The real multi-device gate did not pass")
    return p


def main(phase):
    entry=gate()
    if phase=="infer":
        subprocess.run([sys.executable,"-B","-u",str(ROOT/"src/dec04_augmented_agent_eval.py"),"full"],check=True)
        return
    full=OUT/"full";p=read(full/"PASS.json")
    if (p["status"],p["requests"],p["calls"],p["predictions"],p["manifest"])!=(
            "PASS",5912,5912,sha(full/"agent.npz"),sha(full/"policies.json")):
        raise ValueError("Incomplete independent requests")
    native=ROOT/"evidence/native/augmented-api-dec04/NAVHARD"
    if phase=="native":
        subprocess.run([sys.executable,"-B","-u",str(ROOT/"src/eval_run.py"),"--split","NAVHARD",
                        "--predictions",str(full/"policies.json"),"--out",str(native),"--workers","17","--shards","2","--versions","v2.2"],check=True)
    if read(native/"PASS.json")["versions"]!={"v2.2":{"policies":1,"tokens":5912}}:
        raise ValueError("Incomplete official scoring")
    sys.path.insert(0,str(ROOT/"src/native"));import paired_native as pn
    ds,tokens,cases,mapping,_,_=pn.cohort("navhard","v2.2")
    fields=pn.score.V2_FIELDS
    ref=pn.native_rows(native/"v2.2",["augmented-api"],ds,"v2.2",tokens)[0]
    target=pn.decode(ref,tokens,cases,mapping,fields)
    # Compare against the same frozen construction with the same corrected UNKNOWN prompt.
    amended=read(ROOT/"evidence/resume-1204/augmented-unknown/opened-NAVHARD.json")["results"]["am-joint-synthetic_both-request"]["adapted"]
    original=pn.decode(amended,tokens,cases,mapping,fields)
    if not p["different_tokens"]:
        np.testing.assert_allclose(target,original,atol=1e-12,rtol=0,equal_nan=True)
    rec=[r["session"] for r in parents()[4]]
    pair=pn.contrasts([target],[original],rec,[*fields,"stage_one","stage_two"],10000,20261204)["score"]
    atomic_json(full/"opened.json",{"status":"PASS","scope":"NAVHARD","requests":5912,"groups":225,
                "score":float(target[:,fields.index("score")].mean()),"compared_to_batched":pair,
                "exact_physical_matches":p["exact_physical_matches"],"source":sha(full/"PASS.json"),
                "native_source":sha(native/"v2.2/summary.json"),"gate":sha(entry)})
    print("NavHard",100*pair["arm"],p["exact_physical_matches"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("infer","native","open"));a=p.parse_args()
    main(a.phase)
