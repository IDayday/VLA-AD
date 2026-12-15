"""Freeze six recipes before any training/TEST inspection."""
from native_common_v1 import *
import math
def main():
    setup('freeze_course');import numpy as np,pandas as pd
    meta=read(NV/'resources/DATA.json');cases=read(read(B16/'resources/PHYSICAL_INPUTS.json')['cases']['path'])['cases']
    real=[dict(meta['rows'][i],domain='REAL',identity='REAL|'+meta['rows'][i]['token'],v2_case=cases[i]) for i in meta['indices']['TRAIN']]
    scores=pd.read_csv(IL/'summary/TRAIN/IL_BASE_S0.csv',float_precision='round_trip');bad=set(scores.loc[scores.score<.7,'index'].astype(int));hard=[j for j,r in enumerate(real) if r['global_index'] in bad]
    assert len(real)==85813 and len(hard)==3926
    all_syn=read(ROOT/'manifests/SYNTHETIC_SOURCE_V1.json')['rows'];lookup={r['sample_id']:r for r in all_syn}
    old=B16/'stage2_new_controls_v1';eligible=read(old/'S217_score_aux/ELIGIBILITY_V2.json')['records'];syn=[]
    assert len(eligible)==8192
    for r in eligible:
        assert r['eligible'] and r['legal_TRAIN_ancestry'];c=read(old/'synthetic_cache_v1/formal/SimScale'/r['token']/'COMPLETE.json')
        assert c['frame_type']=='SYNTHETIC' and c['no_original_only_human_exemption']
        assert r['sample_id'] in lookup;syn.append(dict(lookup[r['sample_id']],token=r['token'],v2_cache=c['cache']['path'],v2_cache_proof=ref(old/'synthetic_cache_v1/formal/SimScale'/r['token']/'COMPLETE.json')))
    assert len({r['source_token'] for r in syn})==8192
    save(ROOT/'manifests/DATA_V1.json',dict(status='FROZEN_NATIVE_DATA_AND_VALID_V2_SUPPORT',real=real,hard_offsets=hard,synthetic=syn,
      source_pool_audited=32768,training_synthetic_pool=8192,actual_unique_sources=8192,
      synthetic_pool_choice_before_training='First8192 outcome-free independent natural sources with already independently verified exact official v2 SYNTHETIC support; remaining source pool not used',
      shared_SFT_GRPO_data=True,no_TUNE_TEST_sources=True,IL_base_S0_lt70_failures=len(hard)))
    for number,kind,strategy in [(219,'SFT','HARD_REPLAY'),(220,'SFT','REAL_NATURAL'),(221,'SFT','REAL_SIM'),(222,'GRPO','HARD_REPLAY'),(223,'GRPO','REAL_NATURAL'),(224,'GRPO','REAL_SIM')]:
        batch=64 if kind=='SFT' else 16;steps=math.ceil(85813/batch) if kind=='SFT' else 512;segments=6
        save(ROOT/f'manifests/S{number}_COURSE_V1.json',dict(status='FROZEN_NATIVE_INITIAL_OBSERVATION_COURSE',experiment=f'S{number}',kind=kind,strategy=strategy,seed=SEED,
          world=16,global_batch=batch,local_batch=batch//16,segments=segments,segment_steps=steps,total_updates=steps*segments,
          initial_sampling_epochs=6 if kind=='SFT' else None,initial_updates=steps*segments,not_an_automatic_stopping_budget=True,
          full_TUNE_every_segment=True,TUNE_noise_count=5,learning_rate=1e-5,minimum_lr=1e-6,weight_decay=1e-4,betas=[.9,.95],gradient_clip=1.,precision='16-mixed',
          scheduler='Continuous update cosine1e-5to1e-6 over initial6 segments, resumable state; explicit new tail if rising',
          hard_replay_ratio=.5 if strategy=='HARD_REPLAY' else 0.,synthetic_ratio=.25 if strategy=='REAL_SIM' else 0.,
          same_original_IL=ref(IL/'resources/MODEL.json'),data=ref(ROOT/'manifests/DATA_V1.json'),
          no_best_of_N_at_inference=True,ordinary_native5steps=True,
          meaningful_TUNE_improvement=.03,plateau_rule='At least3 well-spaced fullTUNE checks plus valid learning and decay tail; differences below0.03 treated as small; extend if trend still upward',
          test_not_for_selection=True,no_automatic_extra_seed=True))
    print('SIX_NATIVE_COURSES_FROZEN',len(real),len(hard),len(syn),flush=True)
if __name__=='__main__':main()
