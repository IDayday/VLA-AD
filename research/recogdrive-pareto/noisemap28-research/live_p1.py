"""Run unmodified D0 at width one with four locked autonomous rules on the six-key dev panel."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from eval28 import KEYS, ARCHIVE, panel, check


def main(a):
    import torch
    import curve, extract, solo, table
    import reliable28 as r
    extract.device()
    torch.set_num_threads(1)
    device = torch.device("cuda")
    p = r.p
    dest = Path(os.environ["OUT"])/"reliable28"
    receipt = p.fit26.read(dest/"inner.json")["weights"]
    d0,sha = table.load("D0")
    check(sha==ARCHIVE,"D0-200 archive")
    rows = panel("dev")
    check(0<=a.rank<a.world<=len(rows),"shards")
    ids = rows[a.rank::a.world]
    nav = Path(os.environ["NAV8"])
    t = np.load(nav/"tokens.npy",allow_pickle=False)
    p.records.Frames(os.environ["FEATURE_LOCAL"],nav)
    camera = p.visual(rows,t[rows].astype(str),True)
    parent = p.Decision(Path(os.environ["OLD"])/"Dense4096",1,device)
    check(parent.signature==receipt["Dense4096"],"unlocked V")
    nets = {}
    for name in ("value",*r.ARMS):
        if name=="value":
            net,sig,_ = p.load_model(Path(os.environ["R27"])/"current/value",name,"current",device)
        else:
            net,sig,_ = r.restore(dest/name,name,device)
        check(sig==receipt[name],"unlocked router")
        nets[name] = net
    arms = ("Dense4096",*nets)
    result = {name:[] for name in arms}
    choices = {name:[] for name in arms}
    with torch.inference_mode():
        for i in ids:
            token = str(t[i])
            x = curve.read(i,token)
            h = x["last_hidden_state"]
            e = torch.cat((x["history_trajectory"].flatten(1),x["status_feature"],
                           x["high_command_one_hot"]),1)
            g = torch.as_tensor(camera[i][0][3][None],device=device)
            pred = dict(Dense4096=parent.bind(h,e).v)
            pred.update({k:net(h,e,g) for k,net in nets.items()})
            for name in arms:
                check(pred[name].shape==(1,8) and torch.isfinite(pred[name]).all().item(),"bad route")
                z = int(pred[name].argmax(1)[0])
                choices[name].append(np.eye(8,dtype="f")[z])
                plans = []
                for key in KEYS:
                    eps = torch.as_tensor(curve.rng(token,key,"control").standard_normal((6,1,8,3)),
                                          device=device,dtype=torch.float32)
                    plans.append(solo.solve(d0,x,eps,z))
                result[name].append(plans)
    for name in arms:
        folder = dest/"live"/name
        folder.mkdir(parents=True,exist_ok=True)
        meta = dict(arm=name,sha=sha,checkpoint=receipt[name],world=a.world,panel="dev",
                    forced=False,keys=KEYS,decision="deterministic one-hot, not confidence")
        with (folder/f"rank-{a.rank}.npz").open("xb") as f:
            np.savez(f,row=ids,pi=choices[name],p=np.asarray(result[name])[:,:,None],
                     meta=json.dumps(meta,sort_keys=True),batch_error=0.)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rank",type=int,default=0)
    p.add_argument("--world",type=int,default=1)
    main(p.parse_args())
