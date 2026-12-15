"""Time the frozen single-encoding fallback, retaining the action emitted by each stage."""
import sys
import time

import numpy as np
import torch

from dec04_recovery_deadline import OUT as FOUR
from dec04_student_recovery import OUT, REG, PANELS
from pack_labels import atomic_json
from residual_panel import ROOT, read, sha


@torch.inference_mode()
def main():
    sys.path.insert(0, str(ROOT/"cache/vlm-deps"))
    from credit_inertia_agentinput import model_inputs
    from credit_inertia_agentinput_export import requests, load_request
    from hidden_plan_assess import OUT as HEADS, RUN
    from hidden_plan_train import STRENGTH, SEEDS
    from policy_credit_features import encode
    from replan_latency import Engine
    from spatial_vlm_head import SpatialFrame

    directory=OUT/"deadline-dsw"
    directory.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    engine=Engine(directory/"runtime")
    for seed in SEEDS[:3]:
        p=RUN/f"soft_row-s{seed}"
        if sha(p/"head.pt")!=read(p/"PASS.json")["weights_sha"]:raise ValueError("Changed frozen readout")
    roster=read(FOUR/"roster.json")["requests"]
    if sha(FOUR/"timings.json")!=read(FOUR/"PASS.json")["timings"]:raise ValueError("Incomplete four-frame timing panel")
    catalog={r["token"]:r for r in requests("TUNE-dev")}
    data={r["token"]:load_request(catalog[r["token"]])[0] for r in roster}
    file=ROOT/PANELS["TUNE-dev"]/"student-soft_row-ensemble.npz"
    with np.load(file) as d:registered=dict(zip(d["token"],d["action_id"],strict=True))
    with np.load(OUT/"TUNE-dev/support.npz") as s:
        bases={t:int(ids[i]) for t,ids,i in zip(s["token"],s["ids"],s["base_slot"],strict=True)}
    def batched(t):
        return t.expand(16,*t.shape[1:]).contiguous()
    def one(inp):
        now,_,_=model_inputs(inp)
        frame,ego=engine.scene(now)
        f=SpatialFrame(batched(frame.prefix),batched(frame.grid),batched(frame.calibration))
        x=batched(ego)
        ids,q,feat,best=encode(engine.actor,f,x)
        base=int(best[0])
        tbase=time.perf_counter_ns()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            pred=[net(feat,engine.motion[ids],x).sigmoid() for net in engine.net]
        final=q+STRENGTH*engine.alpha*torch.stack(pred).mean(0)
        word=int(ids[0,final[0].argmax()])
        pose=engine.tr.vocabulary[word].astype(np.float32)
        end=time.perf_counter_ns()
        if pose.shape!=(40,3):raise ValueError("Student output is not a complete trajectory")
        return base,word,tbase,end
    for r in roster[:2]:one(data[r["token"]])
    records=[]
    for index,seq in enumerate((roster,reversed(roster))):
        for r in seq:
            t=r["token"];torch.cuda.synchronize();start=time.perf_counter_ns()
            base,word,tbase,end=one(data[t])
            records.append({**r,"repeat":index,"base_action":base,"student_action":word,
                            "matches_export":bool(word==registered[t] and base==bases[t]),
                            "base_ms":(tbase-start)/1e6,"student_ms":(end-start)/1e6})
    results={}
    for cohort in ("uniform","differences"):
        rs=[r for r in records if r["cohort"]==cohort];n=len(rs)
        results[cohort]={"measurements":n,"distinct_requests":n//2,"matched_raw_and_export":sum(r["matches_export"] for r in rs),
             "median_p95_ms":np.quantile([r["student_ms"] for r in rs],[.5,.95]).tolist(),
             "base_median_p95_ms":np.quantile([r["base_ms"] for r in rs],[.5,.95]).tolist(),
             "by_deadline":{str(c):{"student_ready":sum(r["student_ms"]<=c for r in rs),
                                   "base_only_ready":sum(r["base_ms"]<=c<r["student_ms"] for r in rs),
                                   "different_action_ready":sum(r["student_ms"]<=c and r["student_action"]!=r["base_action"] for r in rs),
                                   "no_new_command":sum(r["base_ms"]>c for r in rs)} for c in (500,750,1000)}}
    atomic_json(directory/"PASS.json",{"status":"PASS","device":torch.cuda.get_device_name(0),"registration":sha(REG),
               "selection":sha(HEADS/"selection.json"),"reference_actions":sha(file),"roster":sha(FOUR/"roster.json"),
               "head_rows":16,"by_cohort":results,"records":records})
    print(results,flush=True)


if __name__=="__main__":
    main()
