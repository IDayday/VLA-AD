"""TUNE-only course completion, frozen20->30 decision, and checkpoint selection."""
from cpt_common_v1 import *
import argparse


def paired_interval(first, second):
    import numpy as np
    meta=read(NV/'resources/DATA.json')
    ids=sorted(meta['indices']['TUNE'])
    sessions=[meta['rows'][i]['session'] for i in ids]
    delta=np.load(first).mean(1)-np.load(second).mean(1)
    assert delta.shape==(17475,) and np.isfinite(delta).all()
    names=sorted(set(sessions))
    sums=np.asarray([delta[np.asarray(sessions)==n].sum() for n in names])
    counts=np.asarray([sessions.count(n) for n in names])
    rng=np.random.default_rng(20261113)
    draws=rng.integers(len(names),size=(10000,len(names)))
    values=sums[draws].sum(1)/counts[draws].sum(1)
    return [float(v) for v in np.percentile(values,[2.5,97.5])]


def select(exp):
    import numpy as np
    cfg=read(ROOT/'configs'/(exp+'.json'))
    U=cfg['updates_per_epoch']
    points=([335,670] if cfg['kind']=='GRPO' else [])+[U*j for j in range(1,cfg['total_epochs']+1)]
    curve=[]
    for update in points:
        p=ROOT/'evaluation'/exp/f'U{update:08d}'/'TUNE/COMPLETE.json'
        if not p.exists():
            return False
        d=read(p)
        assert d['status']=='PASS_NATIVE_POLICY_FULL_OFFICIAL_V2_POPULATION'
        assert d['scenes']==17475 and d['full_population'] and not d['engineering_only'] and d['exact_actual_policy_joint_EC']
        curve.append(dict(update=update,epoch=update/U,ePDMS=d['ePDMS'],source=ref(p),scores=d['result']))
    if cfg['kind']=='SFT':
        decision=ROOT/'analysis'/exp/'EXTENSION_DECISION_V1.json'
        if not decision.exists():
            rule=read(ROOT/'resources/EXTENSION_RULE_V1.json')
            old=max(curve[:15],key=lambda x:x['ePDMS'])
            recent=max(curve[17:20],key=lambda x:x['ePDMS'])
            best=max(curve,key=lambda x:x['ePDMS'])
            slope=float(np.polyfit(np.arange(16,21),[r['ePDMS'] for r in curve[15:20]],1)[0])
            gain=recent['ePDMS']-old['ePDMS']
            ci=paired_interval(recent['scores']['path'],old['scores']['path'])
            extend=best['epoch'] in (18,19,20) and gain>=.05 and slope>0 and ci[0]>0
            save(decision,dict(status='FROZEN_RULE_APPLIED_TO_FULL_TUNE_CURVE',experiment=exp,time=stamp(),
                 rule=ref(ROOT/'resources/EXTENSION_RULE_V1.json'),best_early=old,best_recent=recent,best20=best,
                 recent5_slope=slope,gain_recent_vs_early=gain,paired_session_CI95=ci,extend_to30=extend,
                 TEST_not_read=True,training_loss_not_a_trigger=True))
        if read(decision)['extend_to30']:
            for epoch in range(21,31):
                update=epoch*U
                p=ROOT/'evaluation'/exp/f'U{update:08d}'/'TUNE/COMPLETE.json'
                if not p.exists():
                    return False
                d=read(p)
                assert d['scenes']==17475 and d['exact_actual_policy_joint_EC'] and d['full_population']
                curve.append(dict(update=update,epoch=epoch,ePDMS=d['ePDMS'],source=ref(p),scores=d['result']))
    selected=max(curve,key=lambda x:(x['ePDMS'],-x['update']))
    target=ROOT/'analysis'/exp/'SELECTED_V1.json'
    if not target.exists():
        save(target,dict(status='FROZEN_CPT_TUNE_SELECTED_COMPLETE_COURSE_REPRESENTATIVE',time=stamp(),experiment=exp,
             chosen=selected,complete_curve=curve,finished_budget_epochs=int(curve[-1]['epoch']),
             no_unscored_checkpoint_excluded=True,TEST_not_used=True,
             source_model=ref(ROOT/'runs'/exp/'formal'/f'U{selected["update"]:08d}_COMPLETE.json')))
        print('CPT_COMPLETE_COURSE_TUNE_SELECTED',exp,selected['epoch'],selected['ePDMS'],flush=True)
    return True


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--experiment',required=True)
    select(parser.parse_args().experiment)
