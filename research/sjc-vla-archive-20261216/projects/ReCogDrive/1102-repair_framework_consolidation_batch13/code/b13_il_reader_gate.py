"""Validate both independently accepted IL trajectory storage formats; never regenerate Base."""
from b13_common import *
import argparse
def smoke():
 import numpy as np
 from types import SimpleNamespace
 from b13_il_feedback import worker,BASE,baseline_plans
 manifest=read(BASE/'CASES.json');i=read(NV/'resources/DATA.json')['indices']['TEST'][0];case=manifest['cases'][i]
 worker(SimpleNamespace(K=10,scope='TEST_reader_DSW',rank=i,world=115434,fast=True))
 d=read(BASE/'K10/TEST_reader_DSW/cases'/case['token']/'COMPLETE.json');z=np.load(d['arrays']['path']);assert np.array_equal(z['trajectories'][:,0],np.broadcast_to(baseline_plans(case),(3,5,8,3)));assert abs(z['conditional_own'][:,0]-case['base_own']).max()<1e-8
 atomic(BASE/'TEST_READER_DSW_GATE.json',dict(status='PASS_B13_IL_INDEPENDENT_TEST_READER_DSW',time=stamp(),case=case['token'],source='hash-checked accepted original1010 five-noise records',no_Base_regeneration=True),True)
def gate():
 import numpy as np
 from b13_il_feedback import BASE,baseline_plans
 manifest=read(BASE/'CASES.json');indices=read(NV/'resources/DATA.json')['indices']['TEST'][:64]
 for i in indices:
  case=manifest['cases'][i];d=read(BASE/'K10/test16/cases'/case['token']/'COMPLETE.json');z=np.load(d['arrays']['path']);assert z['terms'].shape==(3,11,5,3) and z['states'].dtype==np.float64;assert all(np.isfinite(z[k]).all() for k in z.files);assert np.array_equal(z['trajectories'][:,0],np.broadcast_to(baseline_plans(case),(3,5,8,3)));assert abs(z['conditional_own'][:,0]-case['base_own']).max()<1e-8
 atomic(BASE/'TEST_READER_REAL16_GATE.json',dict(status='PASS_B13_IL_INDEPENDENT_TEST_READER_REAL16',time=stamp(),scenes=64,candidate_trajectories=9600,accepted_Base_plans_reused=True,actual_Base_S0_replay=True,source_sha_checked=True),True)
def audit():
 import concurrent.futures
 from b13_il_feedback import BASE,baseline_plans
 m=read(BASE/'CASES.json');ids=read(NV/'resources/DATA.json')['indices']['TEST']
 with concurrent.futures.ThreadPoolExecutor(32) as pool:
  for _ in pool.map(lambda i:baseline_plans(m['cases'][i]),ids):pass
 atomic(BASE/'TEST_BASE_SOURCE_AUDIT.json',dict(status='PASS_B13_IL_ALL_TEST_BASE_SOURCE_READERS',time=stamp(),scenes=len(ids),all_model_protocol_seed_and_artifact_hashes_checked=True,old_complete_flag_means_high_quality_not_compute_completion=True,source_definition=str(W/'1010-il_baseline/code/common.py:40'),no_old_source_modified=True),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['smoke','gate','audit']);a=p.parse_args();globals()[a.action]()
