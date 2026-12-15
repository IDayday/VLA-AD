"""Fixed25% natural real replay, no pure-real continuation control and no failure oversampling."""
from b13_common import *
import collections
BASE=ROOT/'stage5_synthetic_rl';_real=None
def load_mixed(row):
 import numpy as np
 global _real
 if row.get('domain')!='REAL_REPLAY':
  from b13_syn_rl_input import case_folder
  z=np.load(read(case_folder(row)/'COMPLETE.json')['result']['path']);return dict(z=z['z'],aux=z['aux'])
 if _real is None:
  d=read(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_z/COMPLETE.json');_real=dict(mapping=np.load(d['mapping'],mmap_mode='r'),paths=d['shards'],opened=collections.OrderedDict())
 shard,offset=_real['mapping'][row['real_index']];shard=int(shard)
 if shard not in _real['opened']:
  p=Path(_real['paths'][shard]);_real['opened'][shard]={k:np.load(p/(k+'.npy'),mmap_mode='r') for k in ['z','aux']}
  if len(_real['opened'])>24:_real['opened'].popitem(last=False)
 return {k:np.array(v[offset]) for k,v in _real['opened'][shard].items()}
def prepare():
 check_code();import numpy as np
 diagnostic=read(BASE/'diagnosis/segment00_SYN_HELD/ACCEPTANCE.json');assert diagnostic['real_TUNE_PDMS_delta']<0 and diagnostic['synthetic_reward_delta']>0
 data=read(BASE/'resources/source_v2/DATA32.json');order=np.random.default_rng(20261113).permutation(len(data['TRAIN']));syn=[dict(data['TRAIN'][int(i)],domain='SYNTHETIC') for i in order[8192:26624]];meta=read(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/DATA.json');ordinary=read(W/'1028-drivor_trajectory_selection_batch8/manifests/ORDINARY.json')['rows'];realids=np.random.default_rng(2026111325).choice(meta['indices']['TRAIN'],6144,replace=False);real=[dict(ordinary[int(i)],domain='REAL_REPLAY',real_index=int(i)) for i in realids];rows=[]
 for j in range(768):rows+=real[j*8:(j+1)*8]+syn[j*24:(j+1)*24]
 assert len(rows)==24576 and len({r['sample_id'] for r in syn})==18432 and len(set(realids))==6144
 atomic(BASE/'resources/REPLAY25.json',dict(status='READY_B13_SYN_RL_REAL25_REPLAY',time=stamp(),rows=rows,real_fraction=.25,real_sampling='natural TRAIN, no quality or outcome filter',parent=ref(BASE/'runs/formal/segment00/COMPLETE.json'),trigger=ref(BASE/'diagnosis/segment00_SYN_HELD/ACCEPTANCE.json'),real_reward='full native real horizon, original GRPO EP10:TTC5:Comfort2',synthetic_reward='observed4s/TTC3.1, EP10:TTC5:Comfort2',not_standard_PDMS_training_objective=True,maximum_continuation_updates=768,original_synthetic_unused_rows_not_repeated=True),True)
def smoke():
 environment('syn_real25_DSW');check_code();import torch,numpy as np,concurrent.futures,multiprocessing
 from b13_syn_rl_core import Learner
 from b13_syn_rl_train import score_init
 rows=read(BASE/'resources/REPLAY25.json')['rows'];rows=[rows[0],rows[8]];values=[load_mixed(r) for r in rows];torch.set_num_threads(1)
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as scorer:
  model=Learner(scorer);parent=read(BASE/'runs/formal/segment00/COMPLETE.json');model.head.load_state_dict(torch.load(parent['weights']['path'],map_location='cuda',weights_only=False)['head']);optimizer=torch.optim.AdamW([p for p in model.head.parameters() if p.requires_grad],lr=1e-5,weight_decay=1e-4,betas=(.9,.95));loss,details=model.loss(torch.tensor(np.stack([v['z'] for v in values]),device='cuda'),torch.tensor(np.stack([v['aux'] for v in values]),device='cuda'),rows);assert torch.isfinite(loss);loss.backward();g=torch.nn.utils.clip_grad_norm_(model.head.parameters(),1.,error_if_nonfinite=True);assert g>0;optimizer.step();model.verify()
 atomic(BASE/'engineering/DSW_REAL25_GATE.json',dict(status='PASS_B13_SYN_REAL25_SINGLE_UPDATE',time=stamp(),loss=float(loss.detach()),gradient=float(g),details=details,original_and_reference_frozen=True),True);print('REAL25_DSW_PASS',flush=True)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','smoke']);a=p.parse_args();{'prepare':prepare,'smoke':smoke}[a.action]()
