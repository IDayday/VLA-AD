"""Prepare only the two PLAN-conditional training seeds; never dispatch here."""
from s215_common_v1 import *
import copy
if __name__=='__main__':
 primary=B16/'configs/NEW/S216_REAL_PLUS_ENTERPRISE.json';cfg=read(primary);rows=[]
 for seed in [20261026,20261028]:
  value=copy.deepcopy(cfg);value.update(name=f'B16_S216_REAL_PLUS_ENTERPRISE_S{seed}',seed=seed,
   S216_conditional_training_repeat=True,repeat_of_configuration=ref(primary))
  path=ROOT/'S216_targeted_build/optional_repeats/configs'/f'S{seed}.json'
  if path.exists():assert read(path)==value
  else:save(path,value)
  rows.append(dict(seed=seed,config=ref(path)))
 p=ROOT/'S216_targeted_build/optional_repeats/PREPARATION_V1.json'
 if not p.exists():save(p,dict(status='PREPARED_NOT_OPENED_OR_SUBMITTED',models=rows,
  decision_requires_primary_complete_TUNE_and_mechanism=True,no_ordinary_TEST_used_to_create_configs=True,
  no_new_library_or_data_or_hyperparameter=True,feedback_and_teacher_reused_identity_exact=True,
  frozen_original_G_and_new_A_F_from_same_declared_init=True))
 print('OPTIONAL_TWO_TRAINING_SEEDS_PREPARED_NO_DLC_TASK_SUBMITTED',flush=True)
