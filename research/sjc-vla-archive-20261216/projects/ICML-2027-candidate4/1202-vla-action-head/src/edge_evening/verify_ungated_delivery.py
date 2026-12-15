"""Bind the one ungated readout to native receipts and verify the portable program."""

from datetime import datetime
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import torch

from hug_fixed_readout import ROOT as POLICIES, load_policy
from transfer_local import SOURCE, TASK
from transfer_new import digest, read


BASE = TASK / "delivery/edge-g2-94-92"
OUT = TASK / "delivery/edge-g2-ungated"
ARM = "same-epsilon-ungated"
LIVE = "local-same-epsilon-ungated"
WAYMO = TASK / "runtime/edge-waymo/extensions"
BENCHMARKS = {"TUNE": (17475, ("v1", "v2"), SOURCE / "tune-confirmation/official/TUNE"),
              "TEST": (12146, ("v1", "v2"), SOURCE / "control-audit/official/TEST"),
              "NAVHARD": (5912, ("navhard",), SOURCE / "control-audit/official/NAVHARD")}


def asset(p):
    return {"path":str(p.relative_to(TASK)), "sha256":digest(p)}


def load_portable():
    p = OUT / "predict.py"
    spec = spec_from_file_location("edge_portable_ungated", p)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def formal_offline(module):
    result={}
    for split,(size,protocols,folder) in BENCHMARKS.items():
        filename=folder/(ARM+".json"); payload=digest(filename)
        export=read(folder/"exports.json")
        if export["files"][ARM]!=payload or export["rows"]!=size:
            raise ValueError("Changed frozen ungated forecast export")
        pairs={}
        for v in protocols:
            p=folder/f"native-{v}/complete.json"; native=read(p)
            if (not native["full_split_covered"] or native["scenes"]!=size or native["predictions"][ARM]["sha256"]!=payload):
                raise ValueError("Submitted forecasts differ from the native scorer inputs")
            m=native["models"][ARM]
            fields={k:m[k] for k in ("value","stage1","stage2") if k in m}
            pairs[v]={**fields,"native":asset(p),"groups":native["groups"],"valid_extended_comfort":m["metric_counts"].get("two_frame_extended_comfort")}
        current={"scenes":size,"prediction":asset(filename),"protocols":pairs,"paired":asset(folder/"paired.json")}
        if split in ("TEST","NAVHARD"):
            endpoint=SOURCE/"official"/split/"drivor-mean.json"
            a,b,y=map(read,(folder/"same-epsilon-hard.json", endpoint, filename))
            keys=sorted(y)
            if len(keys)!=size or set(keys)!=set(a) or set(keys)!=set(b):
                raise ValueError("Missing frozen true endpoints")
            near,direct,expected=(np.asarray([x[k] for k in keys],dtype=np.float32) for x in (a,b,y))
            if not np.array_equal(module.interpolate(near,direct).view(np.uint32),expected.view(np.uint32)):
                raise ValueError("Portable transform diverges from official actions")
            current["all_actions_reconstructed_bitwise"]=True
        result[split]=current
    return result


def waymo(model, live_model):
    aux=WAYMO/"dlc/features-complete.json"; parity=read(WAYMO/"dlc/independent-parity.json")
    if parity["status"]!="WOD_REPLAY_COMPLETE_BINARY_PARITY" or parity["manifest_sha256"]!=digest(aux):
        raise ValueError("Expected accepted Waymo features")
    nodes=read(aux)["frames"]
    root=WAYMO/"heads"/LIVE/"dlc"; accepted=root/"accepted.json"; a=read(accepted)
    if a["status"]!="WOD_EXTENSION_PAIRED_ACCEPTED" or a["arm"]!=LIVE or a["predictions"]["sha256"]!=digest(root/"predicted.json"):
        raise ValueError("The real Waymo readout is not accepted")
    saved=read(root/"predicted.json"); results=root/"row-scores.json"
    if saved["paired_feature_manifest"]["sha256"]!=digest(aux) or len(nodes)!=479 or set(nodes)!=set(saved["trajectories"]) or a["row_scores"]["sha256"]!=digest(results):
        raise ValueError("Waymo coverage or native features changed")
    check=[x for x in sorted(nodes)[::60]][:8]
    for token in check:
        ref=nodes[token]["feature"]; p=Path(ref["path"])
        if digest(p)!=ref["sha256"]:
            raise ValueError("The genuine Waymo feature bytes were changed")
        with np.load(p,allow_pickle=False) as d:
            inputs=[torch.from_numpy(d[k][None]) for k in ("z","query","aux")]
            result=model(*inputs).numpy()
            old=live_model(*inputs).numpy()
        target=np.asarray(saved["trajectories"][token],dtype=np.float32)[None]
        if not np.array_equal(result.view(np.uint32),old.view(np.uint32)) or not np.array_equal(result.view(np.uint32),target.view(np.uint32)):
            raise ValueError("Portable actor disagrees with actual Waymo forecasts")
    cards=TASK/"results/evening-scorecard/waymo.json"; paired=read(cards)
    return {"frames":len(nodes),"sequences":paired["sequences"],"acceptance":asset(accepted),"scorecard":asset(cards),
            "score":paired["scores"][LIVE],"paired":{k:paired["comparisons"][LIVE+" minus "+k] for k in ("local-nominee","local-drivor-mean","expert")},
            "registered_4s_to_5s_extension":True,"heldout_forecasts_bitwise":len(check)}


def hugsim():
    root=TASK/"runtime/edge-evening/hugsim/corrected_heading_v1"/LIVE/"full"
    p=root/"complete.json"; manifest=read(p)
    scorecard=TASK/"results/evening-scorecard/hugsim/paired.json"; summary=read(scorecard)["protocols"]["corrected_heading_v1"]
    entry=POLICIES/LIVE/"isolated/hug-entry.json"; d=read(entry)
    plan=read(root/"protocol.json")
    if ((manifest["scenes"],manifest["reconstructions"],manifest["devices"])!=(436,81,16) or summary["proofs"][LIVE]!=digest(p)
            or manifest["protocol_sha256"]!=digest(root/"protocol.json") or plan["models"][LIVE]!=d
            or digest(Path(d["plugin"]))!=d["plugin_sha256"] or digest(Path(d["weights"]))!=d["weights_sha256"]):
        raise ValueError("Changed full HUGSIM readout or matched native population")
    motion=TASK/"runtime/edge-evening/hug-control-diagnostic/paired-local-same-epsilon-ungated.json"
    if read(motion)["identical_initial_observation"]!=436:
        raise ValueError("The two primary executions do not share the tested initial states")
    paired={}
    for k in ("local-nominee","local-hard-behavior","compact-nominee","expert","local-same-epsilon-hard"):
        query=LIVE+" minus "+k
        if query in summary["comparisons"]:
            paired[k]=summary["comparisons"][query]["hdscore"]
        elif (query:=k+" minus "+LIVE) in summary["comparisons"]:
            v=summary["comparisons"][query]["hdscore"]
            paired[k]={"difference":-v["difference"],"ci95":[-q for q in reversed(v["ci95"])]}
    return {"scenes":436,"reconstructions":81,"controller":"corrected_heading_v1","native":asset(p),"actor":asset(entry),
            "paired_motion":asset(motion),"scorecard":asset(scorecard),"score":manifest["scores"]["hdscore"],"paired":paired,
            "older_hard_margin":.0025,"exact_hard_margin":.008}


def main():
    import json

    torch.set_num_threads(1)
    package=load_portable(); model=package.load_policy()
    live_model=load_policy(POLICIES/LIVE/"isolated/policy.json")
    p=BASE/"example-features.npz"
    with np.load(p,allow_pickle=False) as x:
        assets=[torch.from_numpy(x[k]) for k in ("z","query","aux")]
        output=model(*assets).numpy(); replay=live_model(*assets).numpy()
    if len(output)!=8 or not np.array_equal(output.view(np.uint32),replay.view(np.uint32)):
        raise ValueError("Portable readout diverges on eight real NAVTEST inputs")
    ctl=TASK/"records/edge-cluster/tasks/c4-e4-local-matched-confirm-export.json"
    tune=SOURCE/"tune-confirmation/frozen-policy.json"
    hg=POLICIES/LIVE/"policy.json"
    pool=TASK.parents[1]/"compute-pool/pools/main/results"
    times={"first_original_v2":read(pool/"c4-e4-local-test-v2.json")["time"],"fixed_ungated_controls":read(ctl)["submitted"],
           "fixed_tune_roles":read(tune)["registration_utc"],"fixed_hugsim_policy":read(hg)["registered_utc"]}
    if list(map(datetime.fromisoformat,times.values()))!=sorted(map(datetime.fromisoformat,times.values())):
        raise ValueError("Ungated policy has an invalid registration chronology")
    evidence={"status":"VERIFIED_FIXED_UNGATED_READOUT_AND_NATIVE_RECEIPTS","clock":times,"shared_package":asset(BASE/"policy.json"),
              "shared_backbone":read(BASE/"verification.json")["backbone"],"portable":{f.name:digest(f) for f in (OUT/"predict.py",OUT/"policy.json")},
              "heldout_navtest_bitwise_to_actor":{"rows":len(output),"source":asset(p)},"offline":formal_offline(package),
              "hugsim":hugsim(),"waymo":waymo(model,live_model),"tune_prior_use":read(tune)["historic_exposure"]}
    p=OUT/"verification.json"; tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(evidence,indent=2,sort_keys=True)+"\n"); tmp.replace(p)
    print(evidence["status"],evidence["hugsim"]["score"],evidence["waymo"]["score"],flush=True)


if __name__=="__main__":
    main()
