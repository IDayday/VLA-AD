"""Match objective gradient scales using replayed TRAIN actions only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from continuous import ContinuousActor
from level_loss import level_objective,witness_objective
from matched_data import eligible_actions
from score_pack import PackedDriveSuprim,label_proxy
from train_data import embedding

MODES=['hard_regression','hard_hinge','structured','soft_reward','soft_set','single_level','winner_level','rank_levels','all_high','centroid','medoid','levels','witness','witness_sham']


def model_outputs(corpus,w,ids):
    ck=torch.load(w,map_location='cpu',weights_only=True);model=ContinuousActor(**ck['spec']).eval();model.load_state_dict(ck['state_dict'],strict=True)
    feature=lambda k:np.load(corpus/'TRAIN'/(k+'.npy'),mmap_mode='r')[ids]
    z=torch.from_numpy(feature('z')).view(torch.bfloat16).float();mask=torch.from_numpy(feature('mask'));aux=torch.from_numpy(feature('aux'))
    with torch.no_grad():return torch.cat([model(z[i:i+32],mask[i:i+32],aux[i:i+32]) for i in range(0,len(ids),32)])


def main():
    p=argparse.ArgumentParser();p.add_argument('--scenes',type=int,default=256);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=270483);p.add_argument('--corpus',type=Path,default=Path('runtime/corpus-raw'));p.add_argument('--checkpoint',type=Path,default=Path('runs/raw-mechanism-v1/reversal-s1/weights.pt'));args=p.parse_args();torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    loader=lambda k:np.load(args.corpus/'TRAIN'/(k+'.npy'),mmap_mode='r',allow_pickle=False)
    tokens=loader('token');rng=np.random.default_rng(args.seed);ix=np.sort(rng.choice(len(tokens),args.scenes,replace=False));state=loader('aux')[ix];gt=loader('gt')[ix];pred=model_outputs(args.corpus,args.checkpoint,ix)
    bank=PackedDriveSuprim(Path('results/drivesuprim-pack'));v1=np.load('results/dawam-v1-pack/TRAIN.npy',mmap_mode='r');poses=np.ascontiguousarray(bank.poses_2hz);local=eligible_actions(state,poses,192);near_gt=cKDTree(embedding(poses)).query(embedding(gt),k=32)[1]
    ids=np.stack([np.r_[rng.choice(l,64,replace=False),rng.choice(len(poses),40,replace=False),rng.choice(g,8,replace=False)] for l,g in zip(local,near_gt)]);row=loader('label_row')[ix]
    q=np.stack([.5*label_proxy(bank.targets_at('TRAIN',int(r),actions))+.5*v1[r,actions,5].astype(np.float32) for r,actions in zip(row,ids)])
    scores=torch.from_numpy(q);acts=torch.from_numpy(poses[ids]);action_ids=torch.from_numpy(ids).long();output={}
    for mode in MODES:
        for margin in ([.12,.25,.5] if mode in ['levels','soft_reward','structured','single_level','soft_set'] else [.25]):
            grads=[];values=[];regrets=[]
            for a in range(0,len(ix),16):
                sel=slice(a,a+16);plans=pred[sel].detach().clone().requires_grad_(True)
                if mode in ('witness','witness_sham'):
                    loss=witness_objective(plans,acts[sel],scores[sel],action_ids[sel],margin,'shuffled' if mode=='witness_sham' else 'supported');regret=loss.detach()*0
                else:loss,regret=level_objective(plans,acts[sel],scores[sel],mode,margin)
                g=torch.autograd.grad(loss,plans)[0].reshape(len(plans),-1).norm(dim=-1)*len(plans);grads.extend(g.tolist());values.append(float(loss.detach()));regrets.append(float(regret))
                if mode=='levels' and float(loss.detach())+1e-5<float(regret):raise ArithmeticError('Finite-probe bound violated')
            output[f'{mode}:{margin}']={'mean_gradient':float(np.mean(grads)),'median_gradient':float(np.median(grads)),'mean_loss':float(np.mean(values)),'nearest_regret':float(np.mean(regrets))}
    base=output['hard_regression:0.25']['mean_gradient']
    for d in output.values():d['weight']=round(float(np.clip(.2*base/max(d['mean_gradient'],1e-7),.015,2.0)),6)
    args.out.parent.mkdir(exist_ok=True,parents=True);args.out.write_text(json.dumps(dict(train_scenes=len(ix),seed=args.seed,tokens_sha256=hashlib.sha256(tokens[ix].tobytes()).hexdigest(),source_checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),modes=output),indent=2)+'\n');print({k:d['weight'] for k,d in output.items() if k.endswith(':0.25')},flush=True)

if __name__=='__main__':main()
