"""Reproduce the exact archived W4S DAC teacher on the frozen matched action rows."""

from pathlib import Path
import sys

import numpy as np
import torch

import gtrs_append_transfer_assess as study
from gtrs_append_learning import OUT, SEEDS, source
from gtrs_teacher_source import TASK, digest, read, utc, verify, write

WORLD = TASK/'src/edge_world'
SCALE = TASK/'runtime/edge-scale-support'


def labels(tokens, expected_slots, expected_soft):
    sys.path.insert(0,str(WORLD))
    from external_scorer import FORMULA, values
    from export import teacher

    index = {t:i for i,t in enumerate(tokens)}
    known = set()
    raw = np.zeros_like(expected_soft[...,0])
    artifacts = {}
    peak = 0.
    for folder in sorted(SCALE.glob('part-[0-9][0-9]')):
        path = folder/'teacher-complete.json'
        record = read(path)
        if (record['status']!='accepted' or record['adapter']!=FORMULA or record['logit_names']!=list(teacher.KEYS)
                or record['native_gate_max_abs']!=0 or record['slots']!=64):
            raise ValueError('Existing teacher logits are not from the matched native menu')
        resolved = folder/'teacher-values.npz'
        logit_file = folder/'teacher-logits.npy'
        commands_file = folder/'actions.npz'
        verify(resolved,record['values_sha256'])
        verify(logit_file,record['teacher_logits_sha256'] if 'teacher_logits_sha256' in record else record['logits_sha256'])
        verify(commands_file,record['actions_sha256'])
        with np.load(resolved,allow_pickle=False) as existing, np.load(commands_file,allow_pickle=False) as commands:
            names = existing['tokens'].astype(str).tolist()
            if names!=commands['tokens'].astype(str).tolist():
                raise ValueError('World4Scorer did not condition on same executed G2 menu')
            positions = [(i,index[t]) for i,t in enumerate(names) if t in index]
            full = np.load(logit_file,allow_pickle=False,mmap_mode='r')
            relevant, copied=zip(*positions,strict=True)
            old = existing['values'][list(relevant)]
            logits=full[list(relevant)]
            rescored=values(logits)
            if old.shape!=rescored.shape:
                raise ValueError('Wrong native rescaled W4S shape')
            for offset, j in enumerate(copied):
                if j in known:
                    raise ValueError('Duplicate W4S teacher source row')
                mask = expected_slots[j]>=0
                slots = expected_slots[j,mask]
                np.testing.assert_array_equal(expected_soft[j,mask],old[offset,slots])
                raw[j,mask]=logits[offset,slots,teacher.KEYS.index('drivable_area_compliance')]
                known.add(j)
            peak=max(peak,float(np.max(abs(rescored-old))))
        artifacts[folder.name]={'part':digest(path),'world_logits':digest(logit_file),'same_action_sha256':record['actions_sha256']}
    if known!=set(range(len(tokens))) or peak>2e-6 or not np.isfinite(raw).all():
        raise ValueError(f'Authentic full native W4S DAC replay was not complete ({len(known)} scenes, {peak})')
    return raw, artifacts, peak


def main():
    torch.set_num_threads(3)
    cert, rows = source()
    frozen = OUT/'learning-curve-local.json'
    if not frozen.is_file():
        frozen = OUT/'learning-curve.json'
    previous = read(frozen)
    with np.load(OUT/'commands.npz',allow_pickle=False) as f:
        z = {k:f[k] for k in f.files}
    tokens=z['tokens'].astype(str)
    slot=z['candidate_id']
    keep = slot>=0
    w4s, controls, recovery_delta = labels(tokens,slot,z['soft'])
    teacher = read(OUT/'labels-accepted.json')
    geo = read(OUT/'held-clearance.json')
    gtrs=np.zeros_like(w4s)
    for i,t in enumerate(tokens):
        row=teacher['rows'][str(i)]
        if t!=row['token']:
            raise ValueError('GTRS and W4S label action row mismatch')
        gtrs[i,keep[i]]=row['dac_logits']
    reference = {}
    fit = np.flatnonzero([r['split']=='fit' for r in rows])
    if len(fit)!=2048:
        raise ValueError('Matched control has a different dataset')
    locked = [x for x in study.evaluate_pairs(rows,keep,z['score'],z['native_dac'],geo['results']) if abs(x[3])>=.15]
    row,a,b,change = map(np.asarray,zip(*locked,strict=True))
    track = np.array([r['recording'] for r in rows])[row]
    pair = row,a,b,change
    result = {}
    arms = {'gtrs-dac':gtrs,'w4s-dac':w4s,'w4s-joint':study.logit(np.nan_to_num(z['soft'].mean(-1)))}
    joint = OUT/'joint-replay/labels-accepted.json'
    authorized = joint.with_name('joint-accepted.json')
    if authorized.is_file():
        joint_proof=read(authorized)
        verify(joint,joint_proof['joint_sha256'])
        verify(OUT/'labels-accepted.json',joint_proof['original_sha256'])
        replay=read(joint)
        target=np.zeros_like(gtrs)
        if replay['commands']!=cert['commands'] or replay['roster']!=cert['roster']:
            raise ValueError('The two-by-two control must use the identical original actual commands')
        for i,t in enumerate(tokens):
            row_label=replay['rows'][str(i)]
            if t!=row_label['token']:
                raise ValueError('GTRS replay order changed')
            target[i,keep[i]]=row_label['joint_native_log_score']
        arms['gtrs-joint']=target
    for name,x in arms.items():
        value = x[row,a]-x[row,b]
        reference[name]=study.pair_accuracy(change,value)
        agreement=[]
        accuracy=[]
        for seed in SEEDS:
            pred,_=study.learn(z['latent'],keep,x,fit,seed,'relative-teacher-logit')
            metrics,true_order=study.estimate(pred,x,reference[name],pair,track)
            accuracy.append(true_order)
            agreement.append({'seed':seed,'teacher_order_agreement':metrics['teacher_order_agreement'],
                              'physical_order':metrics['physical_order']})
        result[name] = {'teacher':study.stats(reference[name],track),'student':study.stats(np.mean(accuracy,0),track),
                        'each_seed':agreement, 'paired_seed_accuracy':np.stack(accuracy)}
        print(name,result[name]['student'],flush=True)
    pairs={}
    contrasts=[('gtrs-dac','w4s-dac'),('gtrs-dac','w4s-joint'),('w4s-dac','w4s-joint')]
    if 'gtrs-joint' in arms:
        contrasts += [('gtrs-joint','w4s-joint'),('gtrs-dac','gtrs-joint')]
    for left,right in contrasts:
        current=result[left]['paired_seed_accuracy']-result[right]['paired_seed_accuracy']
        pairs[f'{left}_minus_{right}']={'teacher':study.stats(reference[left]-reference[right],track),
            'student':study.stats(current.mean(0),track),
            'positive_seeds':int((current.mean(1)>0).sum())}
    for value in result.values():
        del value['paired_seed_accuracy']
    signed_gtrs_expected = previous['learning_curve']['relative-teacher-logit']['2048']['arms']['gtrs-dac']['seed_mean_held_physical_order']['accuracy']
    if result['gtrs-dac']['student']['accuracy']!=signed_gtrs_expected:
        raise ValueError('Matched W4S DAC control did not independently reproduce the recorded GTRS score')
    target_path=OUT/('matched-two-by-two-control.json' if authorized.is_file() else 'matched-w4s-dac-control.json')
    write(target_path,{'status':'EXACT_TWOBYTWO_NATIVE_TEACHER_OBJECTIVE_MATCHED_CONTROL' if authorized.is_file()
                               else 'EXACT_FULL_ORIGINAL_W4S_DAC_COMPONENT_MATCHED_CONTROL',
          'finished_utc':utc(),'source_roster':cert['roster'],'frozen_source_curve_sha256':digest(frozen),
          'native_64_action_values_rebuild_max_abs_delta':recovery_delta, 'spliced_scenes':len(rows),
          'fit_scenes':len(fit),'same_held_pairs':len(locked),'held_source_recordings':len(set(track)),
          'seeds':SEEDS,'raw_label_source':'W4S original six native logits from the real 64 scored G2 candidate menu',
          'label_input_proofs':controls,'arms':result,'paired_contrasts':pairs,
          'actual_gtrs_joint_replay_sha256':digest(authorized) if authorized.is_file() else None,
          'scope':'Compare source teacher targets and the physical ordering with matching source actions, inputs, and probe budget.'})


if __name__=='__main__':
    main()
