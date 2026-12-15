"""Independent full-policy comparison and fixed IL quality-group decomposition."""
from native_common_v1 import *
import argparse
def main(exp):
    setup('selected_accept/'+exp,'v2');import numpy as np,pandas as pd
    from nv2_accept import formula
    pointer=ROOT/f'selection/{exp}/CURRENT_REVIEW.json';review=Path(read(pointer)['path']) if pointer.exists() else ROOT/f'selection/{exp}/CURVE_REVIEW_V1.json';selection=read(review);assert selection['status']=='FROZEN_NATIVE_UPDATED_CHECKPOINT_BY_FULL_TUNE' and not selection['decision_uses_TEST']
    segment=selection['selected_segment'];rows=[];meta=read(NV/'resources/DATA.json');main=read(B16/'resources/NEW_BASELINE.json')
    for population in ['TRAIN','TUNE','TEST']:
        folder=ROOT/f'evaluation/{exp}/segment{segment:02d}/{population}';receipt=read(folder/'COMPLETE.json');frames=[];base=[]
        assert receipt['exact_actual_policy_joint_EC'] and receipt['scenes']==len(meta['indices'][population])
        for noise in range(5):
            now=pd.read_csv(folder/f'S{noise}.csv',float_precision='round_trip').sort_values('index');old=pd.read_csv(IL/f'summary/{population}/IL_BASE_S{noise}.csv',float_precision='round_trip').sort_values('index')
            assert np.array_equal(now['index'],old['index']) and np.array_equal(now.token,old.token) and now.valid.all()
            assert np.max(abs(formula(now)-now.score))<1e-12
            frames.append(now);base.append(old)
        score=100*np.asarray([f.score.to_numpy() for f in frames]).T;baseline=100*np.asarray([f.score.to_numpy() for f in base]).T
        assert abs(score.mean()-receipt['ePDMS'])<1e-9
        diff=(score-baseline).mean(1);groups=np.select([baseline.mean(1)<70,baseline.mean(1)<90],['原IL五噪声均分低于70','原IL五噪声均分70至90'],default='原IL五噪声均分至少90');groupstats=[]
        for label in np.unique(groups):
            mask=groups==label;groupstats.append(dict(group=label,scenes=int(mask.sum()),mean_change=float(diff[mask].mean()),contribution=float(diff[mask].sum()/len(diff))))
        sessions=np.asarray(meta['sessions'])[frames[0]['index'].to_numpy(dtype=int)];names,inv=np.unique(sessions,return_inverse=True);counts=np.bincount(inv);sums=np.bincount(inv,weights=diff);rng=np.random.default_rng(20261109);boot=rng.multinomial(len(names),np.full(len(names),1/len(names)),4000);samples=(boot@sums)/(boot@counts)
        fields=['no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','traffic_light_compliance','time_to_collision_within_bound','ego_progress','lane_keeping','history_comfort','two_frame_extended_comfort']
        components={k:dict(updated=float(np.nanmean([f[k].mean() for f in frames])),IL_Base=float(np.nanmean([f[k].mean() for f in base]))) for k in fields}
        rows.append(dict(population=population,scenes=len(diff),ePDMS=float(score.mean()),IL_Base=float(baseline.mean()),delta_IL=float(diff.mean()),per_noise=score.mean(0).tolist(),quality_groups=groupstats,
          session_bootstrap_95CI=np.quantile(samples,[.025,.975]).tolist(),sessions=len(names),single_training_seed_CI_not_seed_uncertainty=True,components=components,zero_outcomes=dict(updated=int((score==0).sum()),IL_Base=int((baseline==0).sum())),source=ref(folder/'COMPLETE.json')))
    save(ROOT/f'acceptance/{exp}_FULL_ACCEPTANCE_V1.json',dict(status='PASS_NATIVE_UPDATED_MODEL_FULL_TRAIN_TUNE_TEST',experiment=exp,training_seed=SEED,noise_count=5,selected_segment=segment,
      selection=ref(review),rows=rows,source_model=ref(ROOT/'runs'/exp/('formal' if exp in ['S221_S10','S222_H25'] else read(ROOT/'resources/ACTIVE_TRAINING_SCOPES_V1.json')[exp])/f'segment{segment:02d}/COMPLETE.json'),
      formal_main_TEST=91.03649903172263,delta_formal_main_TEST=next(r['ePDMS'] for r in rows if r['population']=='TEST')-91.03649903172263,
      native_one_model_no_experts_no_A3_no_F=True,no_Oracle_applicable=True,main_highest_TEST_and_native_full_TUNE_selection_distinguished=True))
    print('NATIVE_SELECTED_MODEL_FULL_SCIENTIFIC_ACCEPTANCE',exp,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('experiment');main(p.parse_args().experiment)
