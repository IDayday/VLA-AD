"""Compare two independent official-cache builds using official v2 scoring."""
import json
import argparse
import lzma
import pickle
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'repos/navsim'))
sys.path.insert(1,str(ROOT/'repos/ChainFlow-VLA/nuplan-devkit'))
from hydra.utils import instantiate
from omegaconf import OmegaConf
from navsim.common.dataclasses import Trajectory
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

root=ROOT/'operations/navhard_baseline_selection_20261125'
parser=argparse.ArgumentParser()
parser.add_argument('--comparison-cache',default='cache_pool_smoke')
parser.add_argument('--receipt',default='CACHE_SCORE_PARITY.json')
args=parser.parse_args()
pred=json.loads((root/'chainflow_forward_smoke/predictions/summary.json').read_text())
assert pred['status']=='passed' and len(pred['records'])==2
cfg=ROOT/'repos/navsim/navsim/planning/script/config'
sampling=TrajectorySampling(num_poses=40,interval_length=0.1)
scorer_cfg=OmegaConf.load(cfg/'pdm_scoring/scorer/pdm_scorer.yaml')
scorer_cfg.proposal_sampling=OmegaConf.create({'_target_':'nuplan.planning.simulation.trajectory.trajectory_sampling.TrajectorySampling','num_poses':40,'interval_length':0.1})
policy_cfg=OmegaConf.load(cfg/'common/traffic_agents_policy/navsim_IDM_traffic_agents.yaml').reactive
results=[]
for rec in pred['records']:
    vals=[];states=[]
    for cache_dir in ['official_metric_smoke_v1',args.comparison_cache]:
        paths=list((root/cache_dir).rglob(rec['token']+'/metric_cache.pkl'));assert len(paths)==1
        with lzma.open(paths[0],'rb') as f:cache=pickle.load(f)
        trajectory=Trajectory(poses=np.load(rec['path'])['trajectory'],trajectory_sampling=TrajectorySampling(num_poses=8,interval_length=0.5))
        simulator=PDMSimulator(sampling);scorer=instantiate(scorer_cfg);policy=instantiate(policy_cfg,sampling)
        frame,simulated=pdm_score(metric_cache=cache,model_trajectory=trajectory,future_sampling=sampling,
                                 simulator=simulator,scorer=scorer,traffic_agents_policy=policy)
        vals.append(frame);states.append(simulated)
    assert list(vals[0].columns)==list(vals[1].columns)
    differences={}
    for col in vals[0].columns:
        a,b=vals[0].iloc[0][col],vals[1].iloc[0][col]
        try:
            np.testing.assert_allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),rtol=0,atol=1e-8,equal_nan=True)
        except (TypeError,ValueError):
            assert a==b,(col,a,b)
        except AssertionError:
            differences[col]=[str(a),str(b)]
    np.testing.assert_allclose(states[0],states[1],rtol=0,atol=1e-8,equal_nan=True)
    assert not differences,differences
    results.append({'token':rec['token'],'stage':rec['stage'],'equal_atol':1e-8})
out={'status':'passed','records':results,'scope':'two individual score calls only; not combined NavHard EPDMS'}
(root/args.receipt).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
