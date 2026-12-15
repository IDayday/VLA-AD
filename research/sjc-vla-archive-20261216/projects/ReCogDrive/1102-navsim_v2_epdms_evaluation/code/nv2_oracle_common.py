"""Two original frozen libraries; candidate labels never enter an ordinary model."""
from nv2_common import *
ORACLE=ROOT/'oracle_two'
LIBRARIES=['D_C8_original','D_C8_double']
FIELDS=['no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','traffic_light_compliance','time_to_collision_within_bound','ego_progress','lane_keeping','history_comfort']

def bank_indices():
 return {'D_C8_original':list(range(9)),'D_C8_double':[0,*range(9,17)]}

def real_catalogue(row):
 import numpy as np
 i=row['index'];original=np.load(B8/'cache/candidates/D_C8_original/TRAJECTORIES.npy',mmap_mode='r');double=np.load(B8/'cache/candidates/D_C8_double/TRAJECTORIES.npy',mmap_mode='r');out=np.concatenate([np.array(original[i]),np.array(double[i,1:])]);assert out.shape==(17,5,8,3);return out

def prepare():
 setup('oracle_two_prepare')
 auth=read(ROOT/'resources/ORACLE_EXTENSION_AUTHORIZATION.json');assert auth['status']=='USER_CONFIRMED_TWO_ORIGINAL_LIBRARIES_ONLY';indices=bank_indices()
 atomic(ORACLE/'PROTOCOL.json',dict(status='FROZEN_NV2_TWO_LIBRARY_ORACLE',time=stamp(),libraries=indices,catalogue_candidates=17,noise_indices=list(range(5)),choice_one_expert_per_scene_across_noises=True,Base_strict_zero=True,single_stage_optimizer='Adjacent-frame chain dynamic programming including EC',two_stage_optimizer='Enumerate first-stage expert pair, then independently optimize each offset-pair over five-noise average of official product',not_ordinary_deployable=True,requires_core_complete=True,CEM_excluded=True),True)
 print('ORACLE_TWO_LIBRARIES_FROZEN',indices,flush=True)

if __name__=='__main__':prepare()
