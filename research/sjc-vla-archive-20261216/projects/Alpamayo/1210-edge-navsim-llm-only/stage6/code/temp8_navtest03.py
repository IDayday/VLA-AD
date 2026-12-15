"""Run a three-scene check and full primary-seed epoch-three NAVTEST on eight PPUs."""
import os,socket
from pathlib import Path
import numpy as np
import eval_stage5,run_evaluation8
from source_data import ROOT,read,write

if __name__=='__main__':
 assert socket.gethostname()=='dlc16bhki3gai6gb-master-0'
 raw=os.environ['CUDA_VISIBLE_DEVICES']
 assert len(raw.split(','))==8
 run=ROOT/'runs/selected65k-v2-b192-e04-r2'
 cp=Path(read(run/'train/epoch-03.json')['checkpoint'])
 record=ROOT/'records/temp8-navtest03'
 eval_stage5.STAGE=ROOT
 eval_stage5.run_evaluation=run_evaluation8
 try:
  os.environ['CUDA_VISIBLE_DEVICES']=raw.split(',')[0]
  smoke=eval_stage5.evaluate(cp,3,record/'smoke',smoke=True)
  assert all(smoke[v]['coverage']==3 for v in ['v1','v2'])
 finally:os.environ['CUDA_VISIBLE_DEVICES']=raw
 write(record/'smoke-accepted.json',dict(status='PASS',checkpoint=str(cp),coverage=3,seed=20261121))
 eval_stage5.from_epoch(run,3)
 official=read(run/'navtest-epoch-03.json')
 assert (official['status'],official['coverage'],official['seed'])==('PASS',12146,20261121)
 with np.load(record/'smoke/pred/00000.npz',allow_pickle=False) as a,np.load(run/'navtest/epoch-03/pred/00000.npz',allow_pickle=False) as b:
  np.testing.assert_array_equal(a['token'],b['token'][:3])
  error=float(np.max(np.abs(a['plan']-b['plan'][:3])))
  np.testing.assert_allclose(a['plan'],b['plan'][:3],rtol=0,atol=1e-5)
 write(record/'accepted.json',dict(status='PASS',node=socket.gethostname(),checkpoint=str(cp),epoch=3,
  seed=20261121,coverage=12146,metrics=dict(pdms=official['pdms'],epdms=official['epdms']),
  gpus=8,workers_per_gpu=4,cpu_scorers=32,replay_cases=3,replay_max_abs_difference=error,
  result=str(run/'navtest-epoch-03.json')))
 print('TEMP8_NAVTEST03_ACCEPTED',official['pdms'],official['epdms'],flush=True)
