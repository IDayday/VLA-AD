"""Measure batch-one CPU action-head inference on real stored Edge visual observations."""
import platform
from time import perf_counter_ns

import numpy as np
import torch

from full_eval import RESULTS, bound_train, deployed, load_head, past_state, trained
from source import TASK, read, sha
from train import json_file

if __name__=="__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    bone="sft-g2"
    mapped, rows, _, feature_sha=bound_train(bone,"design")
    selected=np.sort(np.random.default_rng(271063).choice(len(rows),96,replace=False))
    views=mapped.gather(selected); past=torch.from_numpy(past_state(rows)[selected])
    inputs=[(views["z"][i:i+1],views["query"][i:i+1],past[i:i+1]) for i in range(len(selected))]
    point=trained(bone,"point-v2",270991)
    many=trained(bone,"winner",271011)
    cells=[("G2 1 proposal","point-v2",point,270991),("G2 64 proposals","winner",many,271011)]
    measurements={}
    for label, method, path, seed in cells:
        weights=read(path/"complete.json")["weights_sha256"]
        model=load_head(method,path/"weights.pt",weights)
        expected=np.load(RESULTS/"design"/bone/"exports"/f"{method}-{seed}"/"plans.npy",mmap_mode="r")[selected]
        elapsed=[]; outputs=[]
        with torch.inference_mode():
            for row in inputs[:12]:deployed(model,method,*row)
            for row in inputs:
                start=perf_counter_ns()
                out=deployed(model,method,*row)
                elapsed.append((perf_counter_ns()-start)/1e6)
                outputs.append(out.numpy()[0])
        delta=np.abs(np.stack(outputs)-expected)
        if not np.isfinite(delta).all() or np.max(delta)>5e-4:raise ValueError(f"Batch-one commands differ from the published commands: {np.max(delta)}")
        measurements[label]={"trainable_elements":sum(p.numel() for p in model.parameters()),"buffers":sum(p.numel() for p in model.buffers()),
                             "median_ms":float(np.median(elapsed)),"p95_ms":float(np.quantile(elapsed,.95)),
                             "max_pose_component_abs_vs_batch32":float(delta.max()),"weights_sha256":weights}
    model_name=next((line.split(":",1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")),"unknown")
    dest=TASK/"results/edge-deployment-cost/complete.json";dest.parent.mkdir(parents=True,exist_ok=True)
    json_file(dest,{"rows":len(inputs),"warmup":12,"batch":1,"intraop_threads":torch.get_num_threads(),
                    "cpu":model_name,"machine":platform.machine(),"pytorch":str(torch.__version__),"feature_binding":feature_sha,
                    "scope":"Head and selection on cached causal VLM tokens; excludes camera preprocessing, VLM and simulator.",
                    "measurements":measurements})
    print(measurements,flush=True)
