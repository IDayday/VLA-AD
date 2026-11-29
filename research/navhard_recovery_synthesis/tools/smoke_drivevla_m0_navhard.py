"""Load published DriveVLA-M0 Base and run observation-only NavHard smoke."""
import json
import argparse
import os
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT/'repos/DriveVLA-M0-upstream-7fabe'
sys.path.insert(0,str(REPO));sys.path.insert(1,str(ROOT/'repos/ChainFlow-VLA/nuplan-devkit'))
os.environ['DRIVEVLA_SCORE_RAY']='0'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_MODULES_CACHE']=str(ROOT/'cache/hf_modules_m0')
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'operations/navhard_baseline_selection_20261125/m0_smoke/predictions')
    args=parser.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    report={'status':'running','baseline':'DriveVLA-M0 Base','source_commit':'7fabe160fc9bb41f9278845b36d457bf871f697a',
       'checkpoint':'/mnt/project/DriveVLA-M0-modelscope/best-epoch_26-step_174312.server_merged.ckpt',
       'checkpoint_sha256':'7f7ce61b9492936d9af15c7bb68dc57d53c6629fccd23ac5ae530058286a807d',
       'uses_test_for_training':False,'optimizer_updates':0,'code_patch':'disabled training-only Ray worker construction for inference; adapter reads native trajectory field rather than nonexistent pred_traj',
       'records':[]}
    start=time.monotonic()
    try:
        torch.set_num_threads(4);torch.manual_seed(20261125);torch.cuda.manual_seed_all(20261125)
        torch.cuda.set_per_process_memory_fraction(16*1024**3/torch.cuda.get_device_properties(0).total_memory,0)
        cfg=OmegaConf.load(REPO/'configs/base_model_navtest.yaml')
        cfg.checkpoint_path=report['checkpoint']
        cfg.vlm_config.vlm_path='/mnt/project/DriveVLA-M0-models/InternVL3-2B'
        cfg.action_head_config.image_backbone.model_weights=str(ROOT/'checkpoints/dinov2/model.safetensors')
        agent=instantiate(cfg);agent.initialize();agent.to('cuda');agent.eval()
        agent.feature_builders=agent.get_feature_builders();agent.evaluation=True
        normal=json.loads((ROOT/'operations/navhard_baseline_selection_20261125/input_smoke_v1/observations.json').read_text())['records']
        unknown=json.loads((ROOT/'operations/navhard_baseline_selection_20261125/unknown_command_smoke_observations.json').read_text())['records']
        with torch.inference_mode():
            for row in normal+unknown:
                statuses=[SimpleNamespace(**{k:np.asarray(v) for k,v in e.items()}) for e in row['ego_statuses']]
                command=statuses[-1].driving_command
                assert command.shape==(4,) and np.isin(command,[0,1]).all() and command.sum()==1
                front=SimpleNamespace(image=row['cameras']['cam_f0']['image_path'])
                obs=SimpleNamespace(ego_statuses=statuses,cameras=[None,None,None,SimpleNamespace(cam_f0=front)])
                features={}
                for builder in agent.feature_builders: features.update(builder.compute_features(obs))
                features={k:v.unsqueeze(0) if isinstance(v,torch.Tensor) else v for k,v in features.items()}
                prediction=agent.forward(features)
                poses=prediction['trajectory'].detach().float().cpu().squeeze(0).numpy()
                assert poses.shape==(8,3) and np.isfinite(poses).all()
                path=out/(row['stage']+'_'+row['token']+'.npz');np.savez_compressed(path,trajectory=poses)
                report['records'].append({'token':row['token'],'stage':row['stage'],'unknown':bool(command[3]),'path':str(path)})
        report['status']='passed';report['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
    except Exception:
        report['status']='failed';report['traceback']=traceback.format_exc()
    report['wall_seconds']=time.monotonic()-start
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    if report['status']!='passed':raise SystemExit(1)

if __name__=='__main__':main()
