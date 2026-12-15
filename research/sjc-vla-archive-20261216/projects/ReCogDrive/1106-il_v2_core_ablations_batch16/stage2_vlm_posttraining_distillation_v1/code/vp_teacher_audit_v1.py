"""TRAIN-only frozen teacher branch/physical-target audit; no new teacher choice."""
from vp_common_v2 import *
def main():
    import numpy as np
    source=read(B16/'resources/NEW_BASELINE.json')['feedback']['path'];bank=read(source);entry=next(r for r in bank['rows'] if r['population']=='TRAIN')
    z=np.load(entry['result']['path']);ids=z['indices'].astype(int);choices=z['choice'].astype(int);base=z['Base_ePDMS'];teacher=z['selected_ePDMS']
    assert base.shape==teacher.shape==(85813,5) and len(choices)==85813
    assert abs(float(base.mean())-entry['Base_ePDMS'])<1e-10 and abs(float(teacher.mean())-entry['Oracle_ePDMS'])<1e-10
    manifest=read(ROOT/'manifests/DATA.json');hard={manifest['real'][j]['global_index'] for j in manifest['hard_offsets']};hardmask=np.array([int(i) in hard for i in ids])
    delta=np.load(bank['arrays']['delta'],mmap_mode='r');shift=np.array(delta[ids,choices]);rms=np.sqrt(np.mean(shift.astype(np.float64)**2,axis=1));assert np.all(rms[choices==0]==0.)
    q=base.mean(1);groups=[]
    for label,mask in [('NAT',np.ones(len(ids),bool)),('HARD_S0_lt70',hardmask),('five_noise_lt70',q<70),('five_noise_70to90',(q>=70)&(q<=90)),('five_noise_gt90',q>90)]:
        hist=np.bincount(choices[mask],minlength=33);gain=(teacher-base).mean(1)[mask]
        groups.append(dict(group=label,scenes=int(mask.sum()),teacher_Base_fraction=float(hist[0]/mask.sum()),branch_counts=hist.tolist(),
            teacher_actual_joint_policy_mean_gain=float(gain.mean()),negative_actual_joint_policy_scene_gain_count=int((gain<0).sum()),
            actual_physical_shift_RMS_quantiles=np.quantile(rms[mask],[0,.25,.5,.75,1]).tolist()))
    natural=np.bincount(choices,minlength=33)/len(ids);difficult=np.bincount(choices[hardmask],minlength=33)/int(hardmask.sum())
    save(ROOT/'analysis/FROZEN_TRAIN_TEACHER_TARGET_AUDIT_V1.json',dict(status='PASS_FROZEN_TRAIN_TEACHER_TARGET_AUDIT',source=ref(source),choice_source=entry['result'],groups=groups,
        expected_H50_branch_proportions=(.5*natural+.5*difficult).tolist(),NAT_branch_proportions=natural.tolist(),
        unchanged_teacher_selection=True,TRAIN_only=True,
        joint_neighbor_effects_mean_scene_gain_is_not_isolated_candidate_gain=True,time=stamp()))
    print('FROZEN_TRAIN_TEACHER_TARGET_AUDIT_PASS',[(x['group'],x['scenes'],round(x['teacher_Base_fraction'],4)) for x in groups],flush=True)
if __name__=='__main__':main()
