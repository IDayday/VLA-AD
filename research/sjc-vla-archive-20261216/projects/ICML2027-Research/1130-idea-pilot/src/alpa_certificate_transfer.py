"""Transfer the same four probe labels to a separately frozen Alpamayo action family."""
from hashlib import sha256
from pathlib import Path
import numpy as np
from feedback_data import TASK,save_arrays,save_json
from motion_clearance_eval import file_hash
from motion_evidence import ci_factory
from motion_label_transport import SAFE,HIT,UNKNOWN,geometry_states,initial_mask,certify,representatives
from motion_label_transport_extended import use_wide_grid
from motion_observed import read
from native_il_action_menu import localize
from world_pair_physics import rollout_ego

OUT=TASK/"results/motion-label-transport/alpa20"
BASE=TASK/"results/world-motion-alpa15"
PRIMARY=TASK/"results/motion-label-transport"


def prepare():
    use_wide_grid()
    cs=read(TASK/"inputs/world-motion-alpa15/manifest.json")["cases"]
    with np.load(PRIMARY/"blind-features.npz") as f:
        source={k:f[k] for k in f.files}
    idx={k:i for i,k in enumerate(source["id"])}
    paths=[];stat=[];probe=[];speeds=[]
    for c in cs:
        k=idx[c["id"]];ego=source["ego"][k];rows=[*source["paths"][k,:7]]
        raw=read(BASE/"panel"/(c["id"]+".json"))
        for side in ("slow","fast","repeated_current"):
            plan=np.asarray(raw["branches"][side]["native_trajectory_forward_left_yaw"],dtype=np.float32)[:50]
            fingerprint=sha256(plan.tobytes()+np.asarray(ego,dtype=np.float64).tobytes()).hexdigest()
            with np.load(BASE/"physics/controls"/(fingerprint+".npz")) as cached:
                if not np.array_equal(plan,cached["native"]):raise ValueError("Alpamayo tracked plan changed")
                rows.append(localize(rollout_ego(ego,cached["u"]),ego))
        rows=np.stack(rows);v=source["speeds"][k];q=source["probes"][k]
        states=geometry_states(rows,v);alive=initial_mask(states,q)
        paths.append(rows);stat.append(certify(states,alive));probe.append(q);speeds.append(v)
    save_arrays(OUT/"blind.npz",id=np.array([c["id"] for c in cs]),group=np.array([c["group"] for c in cs]),
                paths=paths,speeds=speeds,probes=probe,prediction=stat)
    save_json(OUT/"lock.json",{"roster_sha256":file_hash(TASK/"inputs/world-motion-alpa15/manifest.json"),
             "input_and_prediction_sha256":file_hash(OUT/"blind.npz"),"code_sha256":file_hash(__file__),
             "candidates":["proceed","yield","IL","IL65","IL25","RL","RL40","Alpa slow input","Alpa fast input","Alpa repeated current"],
             "protocol":"All 20 input-selected reconstructions, same fixed probes, wide grid, local foreground; older raw behavior aggregates had been observed."})


def verify():
    if read(OUT/"lock.json")["input_and_prediction_sha256"]!=file_hash(OUT/"blind.npz"):raise ValueError("Blind panel changed")
    with np.load(OUT/"blind.npz") as f:d={k:f[k] for k in f.files}
    with np.load(PRIMARY/"verified-contacts.npz") as f:previous={k:t[:,:7] for k,t in zip(f["id"],f["actual"],strict=True)}
    result={};records={k:[] for k in ("alpa3","qwen5","combined8")}
    for i,k in enumerate(d["id"]):
        receipt=read(BASE/"physics/alpa15"/(k+".json"))
        draw=next(iter(receipt["seeds"].values()))
        if draw["plans"]!=["slow","fast","repeated-current"]:raise ValueError("Alpamayo candidate order changed")
        h=np.where(draw["foreground_contact"],HIT,SAFE);truth=np.column_stack((previous[k],h));q=d["probes"][i]
        states=geometry_states(d["paths"][i],d["speeds"][i]);rep=representatives(d["paths"][i])
        for name,target in (("alpa3",range(7,10)),("qwen5",range(2,7)),("combined8",range(2,10))):
            t=list(target);prediction=d["prediction"][i][:,t];actual=truth[:,t]
            initial_known={(w,a):int(q[w,a]) for w in range(2) for a in (0,1)}
            alive=initial_mask(states,q);known=initial_known.copy()
            pool=[(w,a) for a in sorted(set(rep[t])-set((0,1))) for w in range(2)]
            n=0
            for step in range(5):
                s=certify(states,alive)
                pending=[p for p in pool if p not in known and s[p]==UNKNOWN]
                if not pending or step==4:break
                def priority(p):
                    z=states[p][alive];a=np.sum(z==HIT);b=np.sum(z==SAFE)
                    return min(a,b),a+b
                p=max(pending,key=priority);y=int(truth[p]);known[p]=y;alive &=states[p]!=-y;n+=1
            for p in pending:known[p]=int(truth[p])
            inferred=np.array([[known[(w,int(rep[a]))] if (w,int(rep[a])) in known else s[w,int(rep[a])]
                               for a in t] for w in range(2)])
            records[name].append({"id":k,"group":d["group"][i],"targets":actual.size,
              "covered":int((prediction!=UNKNOWN).sum()),"wrong":int(((prediction!=UNKNOWN)&(prediction!=actual)).sum()),
              "false_safe":int(((prediction==SAFE)&(actual==HIT)).sum()),"complete_wrong":int((inferred!=actual).sum()),
              "additional_queries":n+len(pending),"standalone_queries":4+n+len(pending),"exhaustive_unique":len(pool)})
    for name,rows in records.items():
        ci=ci_factory([r["group"] for r in rows]);total=lambda k:sum(r[k] for r in rows)
        result[name]={"states":len(rows),"targets":total("targets"),"covered":total("covered"),"wrong":total("wrong"),
                      "false_safe":total("false_safe"),"complete_wrong":total("complete_wrong"),
                      **{k:ci([r[k] for r in rows]) for k in ("additional_queries","standalone_queries","exhaustive_unique")}}
    save_json(OUT/"summary.json",result);save_json(OUT/"case-results.json",records)


if __name__=="__main__":prepare();verify()
