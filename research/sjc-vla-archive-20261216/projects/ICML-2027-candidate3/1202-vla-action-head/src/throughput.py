"""Measure steady-state single-device training on fixed, real model inputs."""
import json
from pathlib import Path
import time
import numpy as np
import torch
from action_head import ActionHead,HeadConfig
from train_head import ROOT,Population,seeded
from pack_labels import atomic_json

seeded(1202)
x=Population(ROOT/'cache/corpus-v1/TRAIN',torch.device('cuda:0'),True,1024)
rows=[]
for width in (192,320):
    for b in (64,128,256):
        seeded(1202);m=ActionHead(HeadConfig(width=width),ROOT/'cache/cells256.npz',ROOT/'cache/tracking-native-v22',torch.device('cuda:0'))
        o=torch.optim.AdamW(m.parameters(),lr=4e-4);durations=[];torch.cuda.reset_peak_memory_stats()
        for i in range(16):
            ix=torch.arange(i*b,(i+1)*b,device=x.device)%len(x)
            torch.cuda.synchronize();s=time.monotonic();o.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):loss,_=m.losses(x.prefix[ix],x.aux[ix],x.labels[ix],x.metrics[ix])
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2.);o.step();torch.cuda.synchronize()
            if i>=5:durations.append(time.monotonic()-s)
        rows.append({'width':width,'batch':b,'median_step_s':float(np.median(durations)),'examples_per_second':float(b/np.median(durations)),
                     'max_bytes':torch.cuda.max_memory_allocated(),'finite_loss':bool(torch.isfinite(loss.detach()))})
        print(json.dumps(rows[-1]),flush=True);del m,o,loss;torch.cuda.empty_cache()
atomic_json(ROOT/'evidence/head-throughput.json',{'status':'PASS','real_train_rows':len(x),'device':torch.cuda.get_device_name(),'measurements':rows})
