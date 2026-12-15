"""Compare held-recording tie ordering by same-capacity students across source sample sizes."""

from itertools import combinations

import numpy as np
import torch
from torch import nn

from gtrs_append_learning import FIT_SIZES, HELD_SIZE, OUT, SEEDS, TEACHER_TARGETS, source
from gtrs_teacher_source import digest, read, utc, write
from source_clearance_screen import recording_bootstrap

STEPS = 640
BATCH = 64


def relative_targets(label, mask, train):
    former, latter = np.triu_indices(label.shape[1], k=1)
    available = mask[:, former] & mask[:, latter]
    raw = label[:, former] - label[:, latter]
    absolute = abs(raw[train][available[train]])
    informative = absolute > 1e-7
    if not informative.any():
        raise ValueError('No nontrivial fitted teacher pair differences')
    scale = float(np.median(absolute[informative]))
    return former, latter, available, np.tanh(raw / scale).astype(np.float32), scale


def learn(features, mask, training_target, train, seed, method):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    f, keep = torch.from_numpy(features), torch.from_numpy(mask)
    visible = f[train][keep[train]]
    mean, sd = visible.mean(0), visible.std(0).clamp_min(.01)
    f = (f-mean)/sd
    network = nn.Sequential(nn.Linear(f.shape[-1], 32), nn.GELU(), nn.Linear(32, 1))
    optimizer = torch.optim.AdamW(network.parameters(), lr=.0012, weight_decay=.02)
    if method=='relative-teacher-logit':
        a, b, valid, target, scale = relative_targets(training_target, mask, train)
        valid_t, target_t = torch.from_numpy(valid), torch.from_numpy(target)
    else:
        scale = float(training_target[train][mask[train]].std())
        target_t = torch.from_numpy(np.where(mask, (training_target-training_target[train][mask[train]].mean())/max(scale,1e-6), 0.).astype(np.float32))
    for _ in range(STEPS):
        idx = rng.choice(train, BATCH, replace=False)
        pred = network(f[idx]).squeeze(-1)
        if method=='relative-teacher-logit':
            predicted = pred[:, a] - pred[:, b]
            pair_loss = nn.functional.smooth_l1_loss(predicted, target_t[idx], reduction='none', beta=.15)
            each = (pair_loss * valid_t[idx]).sum(-1)/valid_t[idx].sum(-1)
            loss = each.mean()
        else:
            valid_here = keep[idx]
            target = target_t[idx]
            normalizer = valid_here.sum(-1,keepdim=True)
            pred_bar = torch.where(valid_here,pred,0.).sum(-1,keepdim=True)/normalizer
            target_bar = torch.where(valid_here,target,0.).sum(-1,keepdim=True)/normalizer
            center = nn.functional.smooth_l1_loss((pred-pred_bar)[valid_here], (target-target_bar)[valid_here], beta=.15)
            abs_value = nn.functional.smooth_l1_loss(pred[valid_here], target[valid_here], beta=.15)
            loss = .80*center + .20*abs_value
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
    with torch.inference_mode():
        predicted = network(f).squeeze(-1).numpy()
    return predicted, scale


def logit(probability):
    bounded = np.clip(np.nan_to_num(probability), 1e-5, 1.-1e-5)
    return np.log(bounded)-np.log1p(-bounded)


def evaluate_pairs(rows, mask, native, dac, geometry):
    result = []
    for i,r in enumerate(rows):
        if r['split']!='held':
            continue
        for a,b in combinations(np.flatnonzero(mask[i]), 2):
            if np.array_equal(native[i,a],native[i,b]) and dac[i,a]==dac[i,b]:
                result.append((i,int(a),int(b),float(geometry[r['token']]['future_clearance_m'][a]
                                                      -geometry[r['token']]['future_clearance_m'][b])))
    return result


def pair_accuracy(ground, difference):
    return np.where(abs(difference) > 1e-8, (np.sign(ground)==np.sign(difference)).astype(float), .5)


def stats(paired, tracks):
    return {'accuracy':float(paired.mean()), **recording_bootstrap(paired,tracks)}


def estimate(predicted, raw_teacher, reference, pairs, tracks):
    row, a, b, truth = pairs
    raw_difference = predicted[row,a]-predicted[row,b]
    accuracy = pair_accuracy(truth, raw_difference)
    teacher_difference = raw_teacher[row,a]-raw_teacher[row,b]
    teacher_support = abs(teacher_difference)>1e-8
    result = {'physical_order':stats(accuracy,tracks),
              'pair_delta_vs_raw_w4s':stats(accuracy-reference,tracks),
              'distinct_student_predictions':int((abs(raw_difference)>1e-8).sum()),
              'teacher_order_agreement':None}
    if len(set(tracks[teacher_support]))>1:
        result['teacher_order_agreement']=stats(pair_accuracy(teacher_difference[teacher_support],raw_difference[teacher_support]),tracks[teacher_support])
    return result, accuracy


def main():
    torch.set_num_threads(3)
    cert, rows = source()
    scores_path = OUT / 'labels-accepted.json'
    geo_path = OUT / 'held-clearance.json'
    source_teacher, clearance = read(scores_path),read(geo_path)
    for item in (source_teacher,clearance):
        if item['roster']!=cert['roster'] or item['commands']!=cert['commands']:
            raise ValueError('Student targets and 10 Hz clearance used inconsistent actual commands')
    with np.load(OUT/'commands.npz',allow_pickle=False) as f:
        p = {k:f[k] for k in ('tokens','candidate_id','score','native_dac','soft','latent')}
    keep = p['candidate_id']>=0
    fit = np.flatnonzero([r['split']=='fit' for r in rows])
    held = np.flatnonzero([r['split']=='held' for r in rows])
    if len(fit)!=FIT_SIZES[-1] or len(held)!=HELD_SIZE or len({rows[i]['recording'] for i in held}) < 15:
        raise ValueError('Learning curve requires the frozen large, cluster-held source split')
    gtrs = np.zeros_like(p['native_dac'])
    gtrs_prob = np.zeros_like(gtrs)
    for i, r in enumerate(rows):
        label=source_teacher['rows'][str(i)]
        if label['token']!=r['token'] or str(p['tokens'][i])!=r['token']:
            raise ValueError('Native candidate order changed under actual action scoring')
        gtrs[i,keep[i]]=label['dac_logits']
        gtrs_prob[i,keep[i]]=label['dac_probabilities']
    dac = np.nan_to_num(p['native_dac'])
    w4s = np.nan_to_num(p['soft'].mean(-1))
    raw = {'gtrs-dac':gtrs_prob, 'w4s-joint':w4s, 'native-dac':dac}
    learning = {'relative-teacher-logit':{'gtrs-dac':gtrs, 'w4s-joint':logit(w4s), 'native-dac':dac},
                'original-probability-regression':raw}
    all_pairs=evaluate_pairs(rows,keep,p['score'],dac,clearance['results'])
    target_pairs=[x for x in all_pairs if abs(x[3])>=.15]
    idx,a,b,truth=map(np.asarray,zip(*target_pairs,strict=True))
    tracks=np.asarray([r['recording'] for r in rows])[idx]
    if len(set(tracks))<15:
        raise ValueError('Too few independent original recordings for boundary preference inference')
    pairs=idx,a,b,truth
    raw_scores={}
    ref=pair_accuracy(truth,w4s[idx,a]-w4s[idx,b])
    for name,y in raw.items():
        value=y[idx,a]-y[idx,b]
        acc=pair_accuracy(truth,value)
        raw_scores[name]={**stats(acc,tracks),'paired_delta_ci95_vs_w4s':recording_bootstrap(acc-ref,tracks)['ci95']}
    table={}
    for method, targets in learning.items():
        table[method]={}
        sizes = FIT_SIZES if method=='relative-teacher-logit' else (512,)
        for n in sizes:
            train=fit[:n]
            arms={}
            predictions={}
            for name in TEACHER_TARGETS:
                run_seeds=[]
                score_runs=[]
                scales=[]
                for seed in SEEDS:
                    model_scores, scale=learn(p['latent'].astype(np.float32,copy=False),keep,targets[name],train,seed,method)
                    metrics, true_order=estimate(model_scores,raw[name],ref,pairs,tracks)
                    run_seeds.append({'seed':seed,**metrics})
                    score_runs.append(true_order)
                    scales.append(scale)
                predictions[name]=np.stack(score_runs)
                arms[name]={'seed_results':run_seeds, 'seed_mean_held_physical_order':stats(predictions[name].mean(0),tracks),
                            'fit_only_target_scale_by_seed':scales}
            for name in TEACHER_TARGETS:
                matched_seed_difference=predictions[name]-predictions['w4s-joint']
                diff=matched_seed_difference.mean(0)
                independent_tracks=np.unique(tracks)
                mean_by_track=[float(diff[tracks==r].mean()) for r in independent_tracks]
                arms[name]['difference_vs_same_capacity_w4s_student']={'value':float(diff.mean()),
                    **recording_bootstrap(diff,tracks),'positive_matched_seed_differences':int((matched_seed_difference.mean(1)>0).sum()),
                    'recordings_positive':sum(v>0 for v in mean_by_track),
                    'recordings_negative':sum(v<0 for v in mean_by_track)}
            table[method][str(n)]={'arms':arms,'fit_recordings':len({rows[i]['recording'] for i in train}),
                                   'fit_native_dac_negative_actions':int(np.sum(keep[train] & (dac[train]<.5)))}
            print(method,n,{name:round(v['seed_mean_held_physical_order']['accuracy'],4) for name,v in arms.items()},flush=True)
    final=table['relative-teacher-logit'][str(FIT_SIZES[-1])]['arms']['gtrs-dac']['difference_vs_same_capacity_w4s_student']
    qualified=final['ci95'][0]>0 and final['positive_matched_seed_differences']==len(SEEDS)
    write(OUT/'learning-curve.json',{'status':'SOURCE_STUDENT_PREFERENCE_GAIN' if qualified else 'NO_REPRODUCIBLE_SOURCE_STUDENT_PREFERENCE_GAIN',
          'finished_utc':utc(),'source_roster':cert['roster'],'label_receipt':digest(scores_path),'geometry_receipt':digest(geo_path),
          'held':{'scenes':len(held),'recordings':len({rows[i]['recording'] for i in held}),
                  'native_exact_tied_pairs':len(all_pairs),'physical_15cm_pairs':len(target_pairs),
                  'recordings_with_physical_15cm_pairs':len(set(tracks)),'geometry_reused_scenes':clearance['reused_shortcut_cases']},
          'fit':{'steps_per_seed_per_arm':STEPS,'batch':BATCH,'seeds':SEEDS,'architecture':'224-32-1 for every arm',
                 'evaluation': 'mean matched seed outcomes within scene, recording cluster bootstrap',
                 'deploy_gate': '2048 same capacity student paired GTRS vs W4S CI lower bound >0 and positive across all matched seeds'},
          'raw_teachers':raw_scores,'learning_curve':table})


if __name__=='__main__':
    main()
