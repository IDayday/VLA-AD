"""A falsification test: transfer the local geometry model to official at-fault labels on natural logs."""
from hashlib import sha256
import time
from pathlib import Path
import numpy as np
from feedback_data import TASK,save_json,save_arrays
from motion_clearance_eval import file_hash
from motion_evidence import ci_factory
from motion_label_transport import grid_class,SAFE,HIT,UNKNOWN
from motion_label_transport_extended import use_wide_grid
from motion_observed import read

BANK=TASK/"results/navsim-native-bank"
OUT=TASK/"results/motion-official-transfer"


def wait(path):
    while not path.exists():time.sleep(15)


def run():
    while True:
        if (BANK/"choices-lock.json").is_file() and (BANK/"official-state.json").is_file():
            info=read(BANK/"official-state.json")
            if info["complete"]==info["expected"]:break
        time.sleep(15)
    roster=read(BANK/"tune-inputs.json")["cases"]
    selections=[]
    for c in roster:
        token=c["query"]["token"];row=read(BANK/"choices"/(token+".json"))
        d=np.asarray(row["tracked_distance_m"])
        order=np.lexsort((np.arange(len(d)),d))
        selections.append({"id":token,"group":c["session"],"eligible":row["physical_applicability"],
            "probes":order[[0,5,10,15]].tolist(),"path_hash":file_hash(BANK/"choices"/(token+".json"))})
    save_json(OUT/"probe-choices.json",{"protocol":file_hash(TASK/"notes/official-label-transfer.md"),"rows":selections})
    # This intake reads only the four registered rows per eligible case; the other candidate values
    # first enter the independent verify phase, after per-candidate predictions have been hashed.
    probe_rows=[]
    for r in selections:
        if not r["eligible"]:
            probe_rows.append([]);continue
        records=read(BANK/"scores"/(r["id"]+".json"))["scores"]
        probe_rows.append([HIT if records[i]["no_at_fault_collisions"]<1-1e-8 else SAFE for i in r["probes"]])
    save_json(OUT/"four-observed.json",{"probes_sha256":file_hash(OUT/"probe-choices.json"),"labels":probe_rows})
    use_wide_grid();pred=[];counts=[]
    for r,labels in zip(selections,probe_rows,strict=True):
        point=np.zeros(16,dtype=np.int8)
        if not r["eligible"]:
            pred.append(point);counts.append(-1);continue
        inputs=read(BANK/"choices"/(r["id"]+".json"));q=np.asarray(inputs["tracked_local_17"])
        speeds=np.unique(np.clip(np.clip(inputs["speed_observed_mps"],0,30)+np.array([-3,-1.5,0.,1.5,3]),0,30))
        state=np.stack([np.concatenate([grid_class(path,v) for v in speeds]) for path in q])
        alive=np.ones(state.shape[-1],bool)
        for idx,y in zip(r["probes"],labels,strict=True):alive &= state[idx]!=-y
        if alive.any():
            point[np.all(state[:,alive]==SAFE,1)]=SAFE
            point[np.all(state[:,alive]==HIT,1)]=HIT
        point[r["probes"]]=UNKNOWN
        counts.append(int(alive.sum()));pred.append(point)
    prediction=OUT/"sealed-labels.npz"
    save_arrays(prediction,id=np.array([r["id"] for r in selections]),group=np.array([r["group"] for r in selections]),
                eligible=np.array([r["eligible"] for r in selections]),status=np.stack(pred),probes=np.asarray([r["probes"] for r in selections]),alive=np.asarray(counts))
    save_json(OUT/"blind-lock.json",{"status_sha256":file_hash(prediction),"observed_sha256":file_hash(OUT/"four-observed.json"),
               "program_sha256":file_hash(__file__),"unseen_per_scene":12})
    verify()


def verify():
    if file_hash(OUT/"sealed-labels.npz")!=read(OUT/"blind-lock.json")["status_sha256"]:raise ValueError("Prediction changed")
    with np.load(OUT/"sealed-labels.npz") as f:d={k:f[k] for k in f.files}
    status=d["status"];truth=[]
    for k in d["id"]:
        raw=read(BANK/"scores"/(k+".json"))["scores"]
        truth.append([HIT if r["no_at_fault_collisions"]<1-1e-8 else SAFE for r in raw])
    truth=np.asarray(truth);target=np.ones(status.shape,bool);target[np.arange(len(target))[:,None],d["probes"]]=False
    summary={}
    for name,rows in (("all",np.ones(len(status),bool)),("central",d["eligible"])):
        valid=target&rows[:,None];covered=valid&(status!=UNKNOWN);safe=covered&(status==SAFE);hit=covered&(status==HIT)
        ci=ci_factory(d["group"][rows])
        ct=(covered.sum(1)/12)[rows]
        summary[name]={"scenes":int(rows.sum()),"drives":len(set(d["group"][rows])),"targets":int(valid.sum()),
            "actual_penalized":int((valid&(truth==HIT)).sum()),"covered":int(covered.sum()),"coverage":ci(ct),
            "inferred_pass":int(safe.sum()),"inferred_penalty":int(hit.sum()),
            "false_pass":int((safe&(truth==HIT)).sum()),"false_penalty":int((hit&(truth==SAFE)).sum()),
            "always_pass_errors_on_identical_subset":int((covered&(truth==HIT)).sum()),
            "no_compatible_geometry":int(((d["alive"]==0)&rows).sum())}
    save_json(OUT/"summary.json",summary);print(summary,flush=True)


if __name__=="__main__":run()
