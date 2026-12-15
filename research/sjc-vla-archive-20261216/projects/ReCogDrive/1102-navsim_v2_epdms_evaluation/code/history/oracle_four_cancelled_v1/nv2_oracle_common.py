"""Four frozen libraries; candidate labels never enter an ordinary model."""
from nv2_common import *
LIBRARIES=['D_C8_original','D_C8_double','CEM_nominal','CEM_double']
FIELDS=['no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','traffic_light_compliance','time_to_collision_within_bound','ego_progress','lane_keeping','history_comfort']

def cem_delta(original):
 import numpy as np
 cfg=read(read(ROOT/'resources/MODEL.json')['library_config']['path']);new=np.array(cfg['new_vectors']);cap=cfg['cap']['multiplier']*max(np.sqrt(np.mean(original[1:]**2,axis=1)).max(),cfg['cap']['RMS_floor']);new*=np.minimum(1,cap/np.maximum(np.sqrt(np.mean(new**2,axis=1)),1e-12))[:,None];return np.concatenate([2*original[[0,*cfg['old_slots']]],new.astype('float32')])

def bank_indices():
 # Unique source catalogue: Base, original8, double8, CEMnew5, CEMdouble8.
 cfg=read(read(ROOT/'resources/MODEL.json')['library_config']['path']);nominal=[0,*[8+k for k in cfg['old_slots']],*range(17,17+len(cfg['new_vectors']))];end=17+len(cfg['new_vectors']);assert len(nominal)==9
 return dict(zip(LIBRARIES,[list(range(9)),[0,*range(9,17)],nominal,[0,*range(end,end+8)]]))

def vector_catalogue(original):
 import numpy as np
 nominal=cem_delta(original);cfg=read(read(ROOT/'resources/MODEL.json')['library_config']['path']);nold=1+len(cfg['old_slots']);out=np.concatenate([original,2*original[1:],nominal[nold:],2*nominal[1:]]);assert out.shape==(30,384) and not out[0].any();return out

def real_catalogue(row):
 import numpy as np
 from nv2_assets import tracks
 i=row['index'];original=np.load(B8/'cache/candidates/D_C8_original/TRAJECTORIES.npy',mmap_mode='r');double=np.load(B8/'cache/candidates/D_C8_double/TRAJECTORIES.npy',mmap_mode='r');cfg=read(read(ROOT/'resources/MODEL.json')['library_config']['path']);nold=1+len(cfg['old_slots']);new=[tracks(row,k)[1] for k in range(nold,9)];enhanced=np.load(ROOT/'oracle/cem_double_trajectories'/row['population']/f'case{i:06d}/TRAJECTORIES.npz');out=np.concatenate([np.array(original[i]),np.array(double[i,1:]),np.array(new),enhanced['trajectories'][1:]]);assert out.shape==(30,5,8,3) and np.array_equal(out[0],enhanced['trajectories'][0]);return out

def prepare():
 setup('oracle_prepare');import numpy as np
 auth=read(ROOT/'resources/ORACLE_EXTENSION_AUTHORIZATION.json');assert auth['status']=='USER_CONFIRMED_ALL_FOUR_LIBRARIES';delta=read(ROOT/'resources/MODEL.json')['library_config'];indices=bank_indices();atomic(ROOT/'oracle/PROTOCOL.json',dict(status='FROZEN_NV2_FOUR_LIBRARY_ORACLE',time=stamp(),libraries=indices,catalogue_candidates=30,CEM_nominal_config=delta,CEM_double='Exactly2 times effective nominal delta, after nominal cap; no additional cap',noise_indices=list(range(5)),choice_one_expert_per_scene_across_noises=True,Base_strict_zero=True,single_stage_optimizer='Adjacent-frame chain dynamic programming including EC',two_stage_optimizer='Enumerate first-stage expert pair, then maximize each offset-pair using five-noise average of official product; groups have disjoint scenes',not_ordinary_deployable=True,requires_core_complete=True),True)
 print('ORACLE_FOUR_LIBRARIES_FROZEN',indices,flush=True)

if __name__=='__main__':prepare()
