"""Reconstruct official Qwen results and paired recording/group contrasts from frozen forecasts."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np

import score_navsim as native
from features_data import TASK
from features_pack import sha
from qwen_final_evaluation import (FAMILIES, LABELS, ROOT, frozen, local, read, staged, store, world_binding)

BOOT_SEED=270871
DRAWS=5000


def session(log):
    return str(log).rsplit('_',2)[0]


def load_rows(path):
    with gzip.open(path,'rt',newline='') as stream:
        rows=list(csv.DictReader(stream))
    tokens={row['token']:row for row in rows}
    if len(tokens)!=len(rows):
        raise ValueError('Native score rows duplicate a full token')
    return tokens


def stat_unit(values,groups):
    values=np.asarray(values,dtype=np.float64); groups=np.asarray(groups)
    valid=np.isfinite(values)
    values,groups=values[valid],groups[valid]
    if not len(values):
        return {'point_difference_pp':None,'eligible_units':0,'number_of_blocks':0,'ci95_bootstrap':None}
    _,inv=np.unique(groups,return_inverse=True); count=np.bincount(inv); sums=np.bincount(inv,weights=values)
    rng=np.random.default_rng(BOOT_SEED); draw=rng.integers(len(count),size=(DRAWS,len(count)))
    values_boot=sums[draw].sum(1)/count[draw].sum(1)
    return {'point_difference_pp':float(values.mean()),'eligible_units':len(values),'number_of_blocks':len(count),
            'ci95_bootstrap':np.quantile(values_boot,[.025,.975]).tolist() if len(count)>1 else None}


def hard_units(rows,groups,cohort):
    """Official two-branches-per-group product, with explicit stage denominators."""
    stage1=[]; stage2=[]; scores=[]; recording=[]
    for a,b,pairs in groups.values():
        ids=[a,b,*(x for pair in pairs for x in pair)]
        sessions={session(cohort[token]['log_name']) for token in ids}
        if len(sessions)!=1:
            raise ValueError('Recordings must not bisect independent whole NavHard groups')
        recording.append(next(iter(sessions)))
        beginnings=[]; continuations=[]
        for k,t in enumerate((a,b)):
            row=rows[t]; w1=float(row['weight']); q1=float(row['score'])
            continuation=[rows[pair[k]] for pair in pairs]
            weights=np.array([float(row['weight']) for row in continuation]); returns=np.array([float(row['score']) for row in continuation])
            if w1<0 or not np.isfinite(w1) or np.any(weights<0) or not np.isfinite(weights).all() or not np.isfinite(returns).all():
                raise ValueError('Invalid official eligibility weights or scores')
            beginnings.append(q1 if w1>0 else np.nan)
            continuations.append(float(weights@returns/weights.sum()) if weights.sum()>0 else np.nan)
        stage1.append(beginnings);stage2.append(continuations)
        scores.append(.5*(beginnings[0]*continuations[0]+beginnings[1]*continuations[1]))
    return np.asarray(scores)*100,np.asarray(stage1)*100,np.asarray(stage2)*100,np.asarray(recording)


def scoring_data(root,protocol,models,freeze):
    split='NAVHARD' if protocol=='navhard' else 'TEST'
    binding=world_binding(split); tokens=sorted(binding); cohort=set(tokens)
    score=root/'scores'/protocol; native_root=score/'native'
    proof=read(score/'complete.json'); receipt=read(native_root/'complete.json'); forecast=read(root/'inference'/split/'complete.json')
    names={m['name'] for m in models}
    if ((proof['status'],proof['official_receipt_sha256'],proof['protocol'],proof['split'],proof['scenes'],proof['policies'],proof['groups_freeze'],
         proof['full_split_covered'],proof['inference_receipt_sha256'])!=('official_qwen_frozen_full',sha(native_root/'complete.json'),protocol,
                split,len(tokens),len(models),freeze,True,sha(root/'inference'/split/'complete.json'))
            or proof['predictions']!=forecast['models'] or set(receipt['models'])!=names
            or sha(native_root/'tokens.npy')!=proof['native_tokens_sha256']):
        raise ValueError('Final analysis only consumes the accepted independent Qwen scorer receipt')
    mapping=read(native.HARD_MAPPING) if protocol=='navhard' else None
    for group in mapping.values() if mapping else []:
        if not set([group[0],group[1],*(x for pair in group[2] for x in pair)]) <= cohort:
            raise ValueError('Unexpected NavHard group keys')
    if mapping and (len(mapping)!=225 or len(tokens)!=5912 or receipt['groups']!=225):
        raise ValueError('Full two-stage official denominator changed')
    observations={}; main_points={}; row_units=None; stage_points={}
    for m in models:
        name=m['name']; base=native_root/name; score_path=base/'per-scene.csv.gz'; formal=receipt['models'][name]
        if sha(score_path)!=formal['files_sha256']['per-scene.csv.gz']:
            raise ValueError('Per-scene official score artifact changed')
        data=load_rows(score_path)
        if set(data)!=cohort:
            raise ValueError('Final released metrics do not cover all declared keys')
        if mapping:
            x,stage1,stage2,recordings=hard_units(data,mapping,binding)
            for v,key in ((stage1,'stage1'),(stage2,'stage2')):
                eligible=int(np.isfinite(v).sum())
                if eligible==0 or abs(float(np.nanmean(v))-formal[key])>2e-7:
                    raise ValueError(f'{name} {key} cannot reproduce the official weighted stage score')
            stage_points[name]={'stage1':formal['stage1'],'stage2':formal['stage2'],
                               'stage1_branch_denominator':int(np.isfinite(stage1).sum()),
                               'stage2_branch_denominator':int(np.isfinite(stage2).sum()),
                               'two_stage_group_denominator':int(np.isfinite(x).sum())}
            row_units=np.asarray(list(mapping)); recordings=np.asarray(recordings)
        else:
            x=np.asarray([float(data[t]['score'])*100 for t in tokens]); row_units=np.asarray(tokens)
            recordings=np.asarray([session(binding[t]['log_name']) for t in tokens]); stage_points[name]={}
            if not np.isfinite(x).all(): raise ValueError('Single-stage official value must use all native scenes')
        if not np.isfinite(x).any() or abs(float(np.nanmean(x))-formal['value'])>2e-7:
            raise ValueError(f'{name}/{protocol} cannot reconstruct the official main metric')
        observations[name]=x
        main_points[name]={'value_pp':formal['value'],'metric_values_pp':formal['metric_values'],'metric_scene_denominators':formal['metric_counts'],
                          'input_scenes':len(tokens),'main_score_units':int(np.isfinite(x).sum()),**stage_points[name]}
    return {'score_receipt_sha256':sha(score/'complete.json'),'official_scorer_sha256':proof['official_receipt_sha256'],
            'scenes':len(tokens),'two_stage_groups':len(mapping) if mapping else None,'models':main_points},observations,row_units,recordings


def summarize_family(group,selected,models,models_score,values,groups,protocol):
    heads={r['name']:r for r in models if r['group']==group}
    if len(heads)!=FAMILIES[group]['trials']:
        raise ValueError('Missing registered frozen seed on final data')
    a,b=LABELS
    methods={}
    for obj in FAMILIES[group]['objectives']:
        rows=sorted((r for r in heads.values() if r['objective']==obj),key=lambda r:r['seed'])
        seed_scores=[{'seed':r['seed'],'name':r['name'],**models_score[r['name']]} for r in rows]
        picks=selected[obj]; pick=picks['point']
        if not set(picks['ranked_seeds'])=={r['name'] for r in rows} or not pick in heads:
            raise ValueError('TUNE selection is outside this matrix of matched objectives')
        observed=np.asarray([r['value_pp'] for r in seed_scores])
        methods[obj]={'frozen_point':pick,'point':models_score[pick],'seed_scores':seed_scores,
                      'all_seeds_mean_pp':float(observed.mean()),'all_seeds_sample_sd_pp':float(np.std(observed,ddof=1))}
    point_a,point_b=(methods[key]['frozen_point'] for key in LABELS)
    seed_a,seed_b=([r for r in methods[key]['seed_scores']] for key in LABELS)
    pairs=[]; deltas=[]
    for x,y in zip(seed_a,seed_b,strict=True):
        if x['seed']!=y['seed']: raise ValueError('Primary contrast seed pairing changed')
        diff=values[x['name']]-values[y['name']]; deltas.append(diff)
        pairs.append({'seed':x['seed'],'left':x['name'],'right':y['name'],'descriptive_difference_pp':x['value_pp']-y['value_pp'],
                      'common_units':int(np.isfinite(diff).sum())})
    x=values[point_a]-values[point_b]; y=np.stack(deltas).mean(0)
    contrasts={}
    for key,v in [('independent_tune_selected_points',x),('matched_training_seed_mean',y)]:
        contrasts[key]={'by_recording':stat_unit(v,groups),'lost_to_noncommon_eligibility':int(np.count_nonzero(~np.isfinite(v)))}
        if protocol=='navhard':
            contrasts[key]['by_whole_official_group']=stat_unit(v,np.arange(len(v)))
    return {'context':'first registered from-scratch replication' if group=='scratch' else 'three-seed aligned confirmation',
            'primary_comparison':[a,b],'objectives':methods,'matched_seed_differences':pairs,'primary_paired_statistics':contrasts},(x,y)


def report(args):
    root=local(args.root); out=local(args.output); models,freeze=frozen(root)
    test=set(world_binding('TEST')); hard=set(world_binding('NAVHARD'))
    combined={}; rows={}
    for protocol in ('v1','v2','navhard'):
        base,values,units,recordings=scoring_data(root,protocol,models,freeze)
        tables={}; archives={}
        for group in FAMILIES:
            selection=freeze[group]['selected_seeds_by_objective']
            tables[group],archives[group]=summarize_family(group,selection,models,base['models'],values,recordings,protocol)
        combined[protocol]={**base,'separate_families':tables,'recording_sessions':len(set(recordings))}
        rows[protocol]={'unit':units,'recording':recordings,'model_names':np.asarray(list(values)),
                        'all_native_model_scores_pp':np.stack(list(values.values())),
                        **{f'{k}_{suffix}':v[i] for k,v in archives.items() for i,suffix in enumerate(('points','paired_seeds'))}}
    with staged(out) as temp:
        for v,content in rows.items():
            with (temp/f'{v}.npz').open('xb') as file: np.savez_compressed(file,**content)
        store(temp/'complete.json',{'status':'accepted_qwen_front_only_separate_confirmations','frozen_families':freeze,
                  'overlap_TEST_NAVHARD_full_tokens':len(test&hard),'fold_decision_only_full_TUNE':True,
                  'statistical_blocks':{'draws':DRAWS,'seed':BOOT_SEED,'baseline':'rank_levels minus single_level within registered family',
                    'interpretation':'uncertainty conditional on the frozen training seeds; pair recordings and whole NavHard groups'},
                  'protocols':combined,'arrays':{v:sha(temp/f'{v}.npz') for v in rows},'source_sha256':sha(Path(__file__))})
    print('Accepted final Qwen matrices and native recording/two-stage paired statistics',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--output',type=Path,default=TASK/'results/qwen-final-v1');report(p.parse_args())
