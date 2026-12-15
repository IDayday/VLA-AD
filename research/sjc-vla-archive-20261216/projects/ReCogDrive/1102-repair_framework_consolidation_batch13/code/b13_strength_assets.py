"""Reusable S2 labels only; no workflow selection, training, queue or expert search."""
from b13_common import *
def main():
 environment('strength_label_preparation');check_code();import numpy as np,torch
 from b13_v1_core import Data,make_model,B8
 torch.set_num_threads(1);data=Data();model=make_model(dict(course='DIRECT3',seed=20261026));original=np.array(data.plans[data.ids,:,0]);normal=model.head.norm_odo(torch.from_numpy(original)).numpy();error=float(np.max(np.abs(normal-data.states[:,:,2])));assert error<3e-7,error
 source=B8/'cache/candidates/D_C8_double/TRAJECTORIES.npy';plans=np.array(np.load(source,mmap_mode='r')[data.ids,:,0]);target=model.head.norm_odo(torch.from_numpy(plans)).numpy();assert target.shape==(32768,9,8,3) and np.isfinite(target).all();root=ROOT/'stage2_strength/preparation/L2'
 payload=npz(root/'FINAL_STATES.npz',indices=data.ids,final_states=target)
 atomic(root/'COMPLETE.json',dict(status='READY_B13_STRENGTH2_FINAL_TEACHER',time=stamp(),result=payload,source_trajectories=ref(source),trajectory_noise=0,source_behavior='actual frozen original-G trajectories; not auxiliary predictions or interpolation',normalization='same original-G norm_odo, affine inverse of final trajectory denormalization',original_exact_teacher_max_roundtrip_error=error,teacher32_indices_identical=True,only_final_state_claimed=True,all_TRAIN_only=True,waiting_for_S1_course=True),True);print('B13_STRENGTH_LABEL_REUSE_PASS',error,flush=True)
if __name__=='__main__':main()
