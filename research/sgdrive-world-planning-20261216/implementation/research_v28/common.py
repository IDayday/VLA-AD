"""Isolated official NAVSIM v2.2 devkit, non-reactive only."""
import json,sys,os,time,subprocess,fcntl,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,pandas as pd
from hydra import initialize_config_dir,compose
from hydra.utils import instantiate
from omegaconf import OmegaConf
import navsim
from navsim.planning.script import run_pdm_score_one_stage as api
from navsim.common.dataclasses import Trajectory
from navsim.evaluate.pdm_score import get_trajectory_as_array,transform_trajectory
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import ego_is_two_frame_extended_comfort as ec
Z=Path(__file__).resolve().parent;D=Z.parent;SRC=D/'references/navsim_v22';N=12146
assert __debug__ and os.uname().nodename==os.environ['EVAL_HOST'] and os.environ['CUDA_VISIBLE_DEVICES']==''
assert Path(navsim.__file__).resolve().parent==SRC/'navsim'
rev=subprocess.check_output(['git','-C',str(SRC),'rev-parse','HEAD'],text=True).strip()
assert rev=='359c7f72304bfa8273e754224a213d3751bd2340'
DATA=D.parent/'qwen_drive_64_wta_20261128/data'
CACHE=DATA/'navtest_v2_metrics'
def read(p):return json.loads(p.read_text())
def save(p,x):
 t=p.with_suffix('.next');t.write_text(json.dumps(x,allow_nan=False,indent=2));t.replace(p)
with initialize_config_dir(version_base=None,config_dir=str(SRC/'navsim/planning/script/config/pdm_scoring')):
 cfg=compose(config_name='default_run_pdm_score',overrides=['experiment_name=sgdrive_v28','traffic_agents=non_reactive','metric_cache_path='+str(CACHE),'output_dir='+str(Z/'score')])
assert cfg.traffic_agents=='non_reactive' and cfg.scorer.config.human_penalty_filter
order=sorted(read(DATA/'navtest_v2_metric_index.json'),key=lambda r:r['token'])
tokens=np.array([r['token'] for r in order]);logs=np.array([r['log'] for r in order])
assert len(set(tokens))==N and len(set(logs))==136 and set(cfg.train_test_split.scene_filter.tokens)==set(tokens)
loader=api.MetricCacheLoader(CACHE)
assert loader.metric_cache_paths=={r['token']:r['cache_path'] for r in order}
sampling=api.TrajectorySampling(num_poses=8,interval_length=.5)
fut=instantiate(cfg.simulator.proposal_sampling)
def lock(name):
 fp=(Z/(name+'.lock')).open('a');fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB);return fp
def init():
 global sim,scorer,traffic
 sim=instantiate(cfg.simulator);scorer=instantiate(cfg.scorer);traffic=instantiate(cfg.traffic_agents_policy.non_reactive,sim.proposal_sampling)
 assert type(traffic).__name__=='LogReplayTrafficAgents'
def batches(pool,fn,items):
 for b in range(0,len(items),256):
  yield from pool.map(fn,items[b:b+256])
if __name__=='__main__':
 init()
 print(rev,type(traffic),len(tokens))
