"""Full-TUNE only sufficiency review, prior to selected-model TEST evaluation."""
from native_common_v1 import *
import argparse,math
def main(experiment,segments,version):
    setup('curve_review/'+experiment);import numpy as np
    course=read(ROOT/f'manifests/{experiment}_COURSE_V1.json');scope='formal' if experiment in ['S221_S10','S222_H25'] else read(ROOT/'resources/ACTIVE_TRAINING_SCOPES_V1.json')[experiment]
    curves=[];states=[]
    for segment in range(segments):
        p=ROOT/f'evaluation/{experiment}/segment{segment:02d}/TUNE/COMPLETE.json';d=read(p)
        assert d['status']=='PASS_NATIVE_POLICY_FULL_OFFICIAL_V2_POPULATION' and d['scenes']==17475 and len(d['per_noise'])==5 and d['exact_actual_policy_joint_EC']
        assert abs(d['ePDMS']-np.mean(d['per_noise']))<1e-9
        training=read(ROOT/f'runs/{experiment}/{scope}/segment{segment:02d}/COMPLETE.json')
        assert not training['engineering_only'] and training['actual_updates']==course['segment_steps'] and training['all_rank_weights_equal'] and training['world']==16
        assert training['trace'] and all(math.isfinite(t['loss']) and math.isfinite(t['gradient']) and t['actual_update'] for t in training['trace'])
        last=training['trace'][-1];states.append(dict(segment=segment,updates=training['completed_updates'],last_lr=last['lr'],seconds=training['seconds'],domain_exposure=training['domain_exposure'],source=ref(ROOT/f'runs/{experiment}/{scope}/segment{segment:02d}/COMPLETE.json')))
        curves.append(dict(segment=segment,sampling_epoch=segment+1 if course['kind']=='SFT' else None,ePDMS=d['ePDMS'],source=ref(p)))
    values=np.array([r['ePDMS'] for r in curves]);best=int(np.argmax(values));tail=values[-3:];threshold=course['meaningful_TUNE_improvement']
    # Extend if the latest 3 spaced checks still improve materially, or the
    # final point establishes a material new high. Decline/flat plus decay can stop.
    slope=float(np.polyfit(np.arange(3),tail,1)[0]);new_high=float(values[-1]-max(values[:-1]))
    extend=bool(slope>threshold/2 or new_high>threshold)
    baseline=read(IL/'summary/TUNE/COMPLETE.json')['mean5']['IL_BASE']
    decision=dict(status='NATIVE_CURVE_EXTENSION_REQUIRED' if extend else 'FROZEN_NATIVE_UPDATED_CHECKPOINT_BY_FULL_TUNE',experiment=experiment,kind=course['kind'],strategy=course['strategy'],training_seed=SEED,
      selected_segment=best,best_updated_TUNE=float(values[best]),E0_TUNE=float(baseline),E0_better=bool(baseline>values[best]),
      deployment_fallback_to_E0_would_apply=bool(baseline>values[best]),best_updated_still_requires_full_TRAIN_TEST=True,
      curves=curves,training=states,last_three_slope=slope,last_new_high=new_high,predeclared_meaningful_threshold=threshold,
      at_least_three_spaced_full_TUNE=True,learning_rate_tail_completed=states[-1]['last_lr']<course['minimum_lr']*1.01,
      decision_uses_TEST=False,one_seed_not_seed_stability=True,training_diagnostics_rank0_trace_plus_all_rank_actual_update_checks=True)
    assert decision['learning_rate_tail_completed'];save(ROOT/f'selection/{experiment}/CURVE_REVIEW_V{version}.json',decision)
    save(ROOT/f'selection/{experiment}/CURRENT_REVIEW.json',dict(ref(ROOT/f'selection/{experiment}/CURVE_REVIEW_V{version}.json'),status=decision['status']),replace=True)
    print('NATIVE_FULL_TUNE_CURVE_DECISION',experiment,decision['status'],best,float(values[best]),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('experiment');p.add_argument('--segments',type=int,required=True);p.add_argument('--version',type=int,required=True);a=p.parse_args();main(a.experiment,a.segments,a.version)
