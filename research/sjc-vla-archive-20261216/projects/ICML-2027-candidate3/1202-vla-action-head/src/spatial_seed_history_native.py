"""Score the fixed per-seed arms and report the equal-beta comparisons."""

import argparse
import subprocess
import sys

import numpy as np

from controller_results import bootstrap
from credit_inertia import DEV, TASK, identity, publish, read
from credit_inertia_formal_data import CONFIRM
from credit_inertia_select import no_ec
from spatial_seed_history import ARMS, OUT, PANEL_SIZES, SEEDS, contract, name, panel


NATIVE=TASK/"evidence/native/spatial-seed-history-v1"
DEV_SCOPES=("TRAIN-fixture","TRAIN-audit","TUNE-dev")


def evaluate(scope,workers,shards):
    root=OUT/scope
    report=read(root/"POLICY-PASS.json")
    if (report["status"],report["contract"],report["manifest_sha256"],report["conditions"])!=(
            "PASS",contract(scope),identity(root/"POLICIES.json"),15):
        raise ValueError("Each seed must supply exactly the five fixed mechanisms")
    dest=NATIVE/scope
    split=scope.split("-")[0]
    panel_file=({"TRAIN":root/"panel.json","TUNE-dev":DEV,"TUNE-confirmation":CONFIRM}).get(
        "TRAIN" if split=="TRAIN" else scope)
    versions=("v2.2",) if split=="NAVHARD" else ("v1.1","v2.2")
    cmd=[sys.executable,"-B","-u",str(TASK/"src/eval_run.py"),"--split",split,
         "--predictions",str(root/"POLICIES.json"),"--out",str(dest),"--versions",*versions,
         "--workers",str(workers),"--shards",str(shards)]
    if panel_file is not None:
        cmd+=["--panel",str(panel_file)]
    subprocess.run(cmd,check=True)
    proof=read(dest/"PASS.json")
    expected={ver:{"tokens":PANEL_SIZES[scope],"policies":15} for ver in versions}
    if (proof["status"],proof["versions"])!=("PASS",expected):
        raise ValueError("Official per-seed command scoring lost registered coverage")
    groups=None
    if split=="NAVHARD":
        groups=225
        source=read(dest/"v2.2/summary.json")["policies"]
        if len(source)!=15 or any(r["mapping_groups"]!=groups for r in source.values()):
            raise ValueError("Official reactive group coverage differs from the registered population")
    publish(root/"NATIVE-COVERAGE.json",{"status":"PASS","contract":contract(scope),"versions":expected,
              "groups":groups,"native_sha256":identity(dest/"PASS.json"),"only_coverage_exposed":scope not in DEV_SCOPES})


def results(scope):
    if scope not in DEV_SCOPES:
        raise ValueError("Formal outputs require an independent opening")
    sys.path.insert(0,str(TASK/"src/native"))
    import score
    from paired_native import load_scores,native_rows

    root=OUT/scope
    native=NATIVE/scope
    proof=read(root/"NATIVE-COVERAGE.json")
    if (proof["status"],proof["contract"],proof["native_sha256"])!=("PASS",contract(scope),identity(native/"PASS.json")):
        raise ValueError("No accepted completed official scores for this registered development scope")
    decisions=read(root/"POLICY-PASS.json")
    names=[name(seed,*arm) for seed in SEEDS for arm in ARMS]
    split=scope.split("-")[0]
    rows=panel(scope)
    tokens=[r["token"] for r in rows]
    groups=np.array([r["session"] for r in rows])
    tables={}
    for version in ("v1.1","v2.2"):
        fields=score.V1_FIELDS if version=="v1.1" else score.V2_FIELDS
        refs=native_rows(native/version,names,split,version,tokens)
        tables[version]={r["name"]:load_scores(r,tokens,tokens,fields,False).loc[tokens,list(fields)] for r in refs}
    fields=("pdms","epdms","no_ec","ec")
    metrics={arm:np.stack((tables["v1.1"][arm]["score"].to_numpy(),tables["v2.2"][arm]["score"].to_numpy(),
                            no_ec(tables["v2.2"][arm]),tables["v2.2"][arm]["two_frame_extended_comfort"].to_numpy()),
                             axis=-1)*100 for arm in names}

    def delta(a,b):
        value=a-b
        result={}
        for i,field in enumerate(fields):
            correct=np.isfinite(value[:,i])
            if field!="ec" and not correct.all():
                raise ValueError(f"Nonfinite accepted seed metric {field}")
            result[field]=({**bootstrap(groups[correct],value[correct,i]),"paired_rows":int(correct.sum())}
                           if correct.any() else None)
        return result

    def averages(values):
        return {key:float(values[np.isfinite(values[:,i]),i].mean()) if np.isfinite(values[:,i]).any() else None
                for i,key in enumerate(fields)}

    output={}
    for seed in SEEDS:
        base=metrics[name(seed,"base",0.)]
        per={}
        for mode,beta in ARMS:
            key=name(seed,mode,beta)
            values=metrics[key]
            per[key]={"points":averages(values),"paired_vs_base":delta(values,base)}
        same=delta(metrics[name(seed,"online",.01)],metrics[name(seed,"request",.01)])
        output[seed]={"policies":per,"online_minus_request_at_001":same}
    report={"status":"PASS","scope":scope,"contract":contract(scope),"rows":len(rows),
            "source_recordings":len(set(groups)),"request_prior_per_seed":decisions["request_prior_per_seed"],
            "online_adjacent_edges":decisions["online_adjacent_edges"],"paired_per_seed":output,
            "native_sha256":identity(root/"NATIVE-COVERAGE.json")}
    publish(root/"REPORT.json",report)
    if scope!="TRAIN-fixture":
        publish(TASK/"evidence"/f"spatial-seed-history-{scope.lower()}-v1.json",report)
    print(scope,"independent seeds accepted",len(rows),"rows",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scope",choices=PANEL_SIZES)
    p.add_argument("phase",choices=("native","report"))
    p.add_argument("--workers",type=int,default=24)
    p.add_argument("--shards",type=int,default=2)
    a=p.parse_args()
    if a.phase=="native":
        evaluate(a.scope,a.workers,a.shards)
    else:
        results(a.scope)
