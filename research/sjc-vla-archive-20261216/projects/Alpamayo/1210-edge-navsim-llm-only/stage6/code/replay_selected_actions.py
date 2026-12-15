"""Motion-only CPU replay of matched training samples with the checkpoint's actual action fit."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate
from source_data import ROOT, SIM_ROOT, NAV_INDEX, read, write, frames_at, local_poses, global_planar
from navsim_data import resample
from alpamayo2edge_sft.models.geometry import CPUCholesky

RUN = ROOT / "runs/selected65k-v2-b192-e04-r2"
CACHE = ROOT / "work/diagnose-selected"

def pair_data(item):
    synth, real = item
    _, _, parent, log, idx = real
    _, partition, child, fname, _, end = synth
    assert parent == child.split("-")[0]
    h = frames_at(NAV_INDEX/f"{log}.inputs.pkl")[2][idx][0]
    times, poses = frames_at(NAV_INDEX/f"{log}.targets.pkl")[idx]
    fs = frames_at(SIM_ROOT/"navsim_logs"/partition/fname)[:end+1]
    assert fs[3]["log_token"] == child
    a = np.array([global_planar(f) for f in fs])
    p = local_poses(a, a[3])
    t = np.array([f["timestamp"]-fs[3]["timestamp"] for f in fs[3:]])
    return (h, times, poses), (p[:4], t, p[3:])

def fit(samples, count, cfg):
    space = instantiate(dict(cfg["action_space_cfg"], n_waypoints=count))
    def inputs(z):
        h, t, f = z
        return (*resample(np.arange(-3,1)*500000,h,np.arange(-19,1)*100000),
                *resample(t,f,np.arange(1,count+1)*100000))
    tensors = [torch.cat(x,dim=0) for x in zip(*map(inputs,samples))]
    with CPUCholesky():
        action = space.traj_to_action(*tensors)
    lo, hi = (action.new_tensor(cfg[k]) for k in ("dims_min","dims_max"))
    n = cfg["num_bins"]-1
    token = ((action-lo)/(hi-lo)*n).round().clamp(0,n)
    decoded = token/n*(hi-lo)+lo
    sign = np.sign([-z[0][-2,2] for z in samples])
    def yaw(act):
        _, rot = space.action_to_traj(act,*tensors[:2])
        phi = torch.rad2deg(torch.atan2(rot[:,4,1,0],rot[:,4,0,0])).numpy()
        return phi*sign
    cont, disc = yaw(action), yaw(decoded)
    assert np.isfinite(cont).all() and np.isfinite(disc).all()
    return dict(n=len(samples),history=float(np.mean([np.rad2deg(abs(z[0][-2,2])) for z in samples])),
                next_raw=float(np.mean(np.array([np.rad2deg(z[2][1,2]) for z in samples])*sign)),
                next_action=float(cont.mean()),next_token_roundtrip=float(disc.mean())), cont

def main():
    torch.set_num_threads(1)
    cfg = read(RUN/"train/checkpoint-1744/config.json")
    tok = cfg["future_traj_tokenizer_cfg"]
    assert tok["action_space_cfg"] == cfg["expert_config"]["action_space_cfg"]
    real = pd.read_pickle(CACHE/"real.pkl")
    all_pdm = pd.read_pickle(ROOT/"work/teacher.pkl")
    roster = read(RUN/"roster.json")
    sim_rows = {r[2]:r for r in roster if r[0]=="simscale4"}
    real_rows = {r[2]:r for r in roster if r[0]=="navsim6"}
    df = all_pdm[all_pdm.child.isin(sim_rows)].merge(real,left_on="parent",right_on="token",suffixes=("_p","_r"))
    mask=(df.speed_p-df.speed_r).abs().lt(1)&(df.history_turn_p-df.history_turn_r).abs().lt(1)&df.cmd_p.eq(df.cmd_r)
    for suf in ["_p","_r"]:
        mask &= df["speed"+suf].gt(2)&df["speed"+suf].le(10)&df["history_turn"+suf].abs().between(2,10)
    pairs = df[mask]
    with ThreadPoolExecutor(3) as pool:
        human,sim=zip(*pool.map(pair_data,[(sim_rows[c],real_rows[p]) for c,p in zip(pairs.child,pairs.parent)]))
    full,real64 = fit(human,64,tok)
    cut,real40 = fit(human,40,tok)
    short,sim40 = fit(sim,40,tok)
    assert len(human)==499
    out=dict(status="PASS",pairs=len(human),parents=int(pairs.parent.nunique()),checkpoint_step=1744,
        real64=full,real40=cut,pdm40=short,mean_abs_cut_effect=float(np.abs(real64-real40).mean()),
        mean_abs_source_gap=float(np.abs(sim40-real40).mean()),
        criteria="Full real parent, same command, both speed (2,10] m/s and prior |turn| [2,10] deg. Speed and signed turn differ by <1 m/s and <1 deg.",
        units="Heading after 0.5 seconds in degrees, multiplied by the sign of history turn. CPU action and token round trip, not model outputs.")
    write(ROOT/"records/selected-action-replay.json",out)
    print(json.dumps(out,indent=2))
if __name__ == "__main__":
    main()
