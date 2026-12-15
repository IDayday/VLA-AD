"""Reveal only sealed TUNE diagnostics and compare two frozen direct policy families."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
from time import monotonic
from uuid import uuid4

import numpy as np

TASK=Path(__file__).resolve().parents[1]
CONTRACT=TASK/'research/conditional-supervision-contract.md'
LOCK=TASK/'records/conditional-supervision-lock.json'
FEATURES=TASK/'runtime/conditional-supervision-features'
SCORE_ROOT=TASK/'results/level-confirm-tune'
OUT=TASK/'results/conditional-supervision'
RECIPES=TASK/'config/level-confirm.json'
TRAIN_ROOT=TASK/'runs/level-confirm'
KIND={'native48':(512,48),'native64':(512,64),'public48':(17475,48)}
PROTOCOLS=('v1','v2')
LAMBDA=.1
BOOT_SEED=270952
DRAWS=5000
FOLDS=4
MIN_GAIN=.25
SCORE_GROUPS=('rank-levels','hard-regression')
ARMS=tuple(f'{kind}-s{s}' for kind in SCORE_GROUPS for s in (1,2,3))
NO_LEAK={'level_confirm_outcome_predictions_opened':False,
         'level_confirm_outcome_scores_opened':False,'test_inputs_opened':False,
         'expert_gt_opened':False,'input_open_whitelist_enforced':True}
FEATURE_NAMES=('q_max','q_mean','q_range','q_std','q_zero_fraction','q_top005_fraction',
               'q_entropy_10bin','q_distinct_levels','speed_mps','nav_left','nav_straight',
               'nav_right','nav_stopped','warm_nearest_top005_phi_mean')
NATIVE_MENU=TASK/'manifests/score-clean-4096-512/TUNE.npz'
CORPUS=TASK/'runtime/corpus-raw/TUNE'
BOUND_FEATURE_SOURCES=(CONTRACT,LOCK,RECIPES,NATIVE_MENU,
    *(CORPUS/f'{k}.npy' for k in ('token','session','log')),
    TASK/'results/clean-labels/v1-TUNE.npy',TASK/'results/clean-labels/v2-TUNE.npy',
    TASK/'results/dawam-v1-pack/TUNE.npy',TASK/'results/drivesuprim-pack/tokens.npy')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path,obj):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)
        f.write('\n')


def utc():
    return datetime.now(timezone.utc).isoformat()


def check_lock():
    d=read(LOCK)
    if (d['status']!='frozen_before_conditional_outcomes'
            or d['outcome_sources_opened_for_joint_analysis'] is not False
            or d['contract_sha256']!=sha(CONTRACT)):
        raise ValueError('The pre-outcome registration is missing or changed')
    return d['contract_sha256']


def decode(items):
    if items.dtype.kind not in 'SU':
        raise ValueError('Use explicit immutable string identities')
    return items.astype(str)


def safe_feature_path(key):
    p=Path(key)
    if p.is_absolute():
        raise ValueError('Feature sources must declare task-relative identities')
    path=(TASK/p).resolve()
    if not path.is_relative_to(TASK):
        raise ValueError('Unexpected feature source outside the task')
    for namespace in (SCORE_ROOT,TRAIN_ROOT):
        if path.is_relative_to(namespace):
            raise ValueError('A feature source claims a frozen outcome artifact')
    ident=p.as_posix().lower()
    if re.search(r'(^|[/_.-])(navtest|navhard|test)([/_.-]|$)',ident):
        raise ValueError('Feature sources may not bind TEST artifacts')
    return path


def load_panel(path,count,candidates):
    with np.load(path,allow_pickle=False) as f:
        until={'tokens','sessions','C','g','X','feature_names','candidate_ids','menu_origin','logs','q','hard_regression_losses'}
        if not until.issubset(f.files):
            raise ValueError(f'{path.name} is missing registered feature inputs')
        p={k:f[k] for k in until}
    tokens=decode(p['tokens'])
    sessions=decode(p['sessions'])
    logs=decode(p['logs'])
    labels=decode(p['feature_names'])
    c=p['C']; gate=p['g']; x=p['X']; a=p['candidate_ids']
    origins=p['menu_origin']; q=p.pop('q'); loss=p.pop('hard_regression_losses')
    candidate_shape=(count,candidates)
    if (tokens.shape!=(count,) or sessions.shape!=(count,) or len(set(tokens))!=count
            or any(re.fullmatch(r'[0-9a-f]{16}',t) is None for t in tokens)
            or len(set(sessions))!=32 or any(not s for s in sessions)
            or logs.shape!=(count,) or any(
                log.rsplit('_',2)[0]!=session for log,session in zip(logs,sessions,strict=True))
            or not np.array_equal(labels,FEATURE_NAMES)
            or c.shape!=(count,) or c.dtype.kind!='f' or not np.isfinite(c).all()
            or np.any(c<0) or np.any(c>1)
            or gate.shape!=(count,) or gate.dtype.kind!='b' or not np.array_equal(gate,c>.05)
            or x.shape!=(count,len(labels)) or x.dtype.kind!='f' or not np.isfinite(x).all()
            or a.shape!=candidate_shape or a.dtype.kind not in 'iu'
            or origins.shape!=candidate_shape or origins.dtype.kind not in 'iu'
            or min(a.ravel())<0 or np.any(np.diff(np.sort(a,axis=1),axis=1)==0)
            or q.shape!=candidate_shape or not np.isfinite(q).all() or np.any((q<0)|(q>1))
            or loss.shape!=candidate_shape or not np.isfinite(loss).all() or np.any(loss<0)):
        raise ValueError(f'Unregistered, duplicated or incomplete panel {path.name}')
    near=loss<=loss.min(axis=1,keepdims=True)+1e-5
    rebuilt_c=q.max(axis=1)-np.max(np.where(near,q,-np.inf),axis=1)
    if not np.array_equal(rebuilt_c,c):
        raise ValueError(f'{path.name} does not reproduce C from the finite menu and its losses')
    command=x[:,9:13]
    if np.any((command!=0)&(command!=1)) or not (command.sum(axis=1)==1).all():
        raise ValueError(f'{path.name} is missing the one-hot visible navigation command')
    p.update(tokens=tokens,sessions=sessions,logs=logs,feature_names=labels,
             X=x.astype(np.float64,copy=False))
    return p


def panel_match(panels):
    n=panels['native48']; sens=panels['native64']; public=panels['public48']
    if (not np.array_equal(n['tokens'],sens['tokens']) or not np.array_equal(n['sessions'],sens['sessions'])
            or any(not np.array_equal(n['feature_names'],m['feature_names']) for m in panels.values())):
        raise ValueError('Feature covariates, ordering or native insensitive-menu population changed')
    ori=sens['menu_origin']
    primary_origin=np.repeat([0,1],[32,16])
    if (not (ori==np.r_[primary_origin,np.repeat(4,16)]).all()
            or not (n['menu_origin']==primary_origin).all()
            or not (public['menu_origin']==primary_origin).all()
            or not np.array_equal(n['candidate_ids'],sens['candidate_ids'][:,:48])):
        raise ValueError('Primary panels must use exact 32 local and 16 global commands')
    if np.any(n['candidate_ids']>=256) or np.any(sens['candidate_ids']>=256) or np.any(public['candidate_ids']>=8192):
        raise ValueError('Native and public word banks have different ID ranges')
    pmap={t:i for i,t in enumerate(public['tokens'])}
    at=np.asarray([pmap[t] for t in n['tokens']],dtype=int)
    other=~np.isin(public['tokens'],n['tokens'])
    if (len(at)!=512 or int(other.sum())!=16963 or not all(
            np.array_equal(n[k],public[k][at]) and np.array_equal(n[k],sens[k]) for k in ('sessions','logs'))):
        raise ValueError('Independent-source coverage must be exactly overlap 512 plus remaining 16,963')
    with np.load(NATIVE_MENU,allow_pickle=False) as roster:
        if any(not np.array_equal(roster[source],sens[panel]) for source,panel in (
                ('tokens','tokens'),('sessions','sessions'),('logs','logs'),
                ('candidate_ids','candidate_ids'),('menu_origin','menu_origin'))):
            raise ValueError('Native arm does not match the originally scored 64-action menu')
    for source,panel in (('token','tokens'),('session','sessions'),('log','logs')):
        if not np.array_equal(np.load(CORPUS/f'{source}.npy',allow_pickle=False),public[panel]):
            raise ValueError('Public source and full TUNE corpus disagree on scene identity or order')
    return at,other


def feature_seal(root,hash_workers=4):
    locked=check_lock()
    root=Path(root).resolve()
    if root!=FEATURES.resolve():
        raise ValueError('The only real source is the preregistered feature directory')
    registry=root/'SEALED.json'
    d=read(registry)
    if (d['status']!='sealed' or d['split']!='TUNE' or d['mode']!='full' or d['contract_sha256']!=locked
            or set(d['panels'])!=set(KIND)
            or any(d['audit'].get(k) is not v for k,v in NO_LEAK.items())
            or tuple(d['feature_names'])!=FEATURE_NAMES
            or not {str(p.relative_to(TASK)) for p in BOUND_FEATURE_SOURCES}.issubset(d['sources_sha256'])):
        raise ValueError('All three full prediction-blind feature panels and matching contract are required')
    panel_hashes={}
    for name,(size,k) in KIND.items():
        row=d['panels'][name]
        file=root/f'{name}.npz'
        if (row['file']!=file.name or not file.resolve().is_relative_to(root)
                or (row['rows'],row['candidates'],row['sessions'])!=(size,k,32)
                or sha(file)!=row['sha256']):
            raise ValueError(f'Panel {name} SHA, full denominator or identity differs')
        panel_hashes[name]=row['sha256']
    sources=d['sources_sha256']
    paths=[safe_feature_path(name) for name in sources]
    for name in d['audit']['opened_input_paths']:
        safe_feature_path(name)
    with ThreadPoolExecutor(max_workers=hash_workers) as pool:
        for name,digest in zip(sources,pool.map(sha,paths),strict=True):
            if digest!=sources[name]:
                raise ValueError(f'Pre-outcome feature source changed: {name}')
    panels={name:load_panel(root/f'{name}.npz',n,k) for name,(n,k) in KIND.items()}
    for name,panel in panels.items():
        roster_sha=hashlib.sha256('\n'.join(panel['tokens']).encode()).hexdigest()
        if d['panels'][name]['token_roster_sha256']!=roster_sha:
            raise ValueError(f'{name} token roster SHA differs')
    common,other=panel_match(panels)
    return panels,common,other,{'contract_sha256':locked,'pre_outcome_lock_sha256':sha(LOCK),'seal_sha256':sha(registry),
        'panels_sha256':panel_hashes,'sources_sha256':sources}


def verify_recipe():
    doc=read(RECIPES)
    arms={r['name']:r for r in doc['trials'] if r['name'] in ARMS}
    if set(arms)!=set(ARMS) or doc['common']['steps']!=7200:
        raise ValueError('The six registered matched checkpoints are required')
    witnesses={}
    for name in ARMS:
        path=TRAIN_ROOT/name/'complete.json'
        r=read(path)
        want=doc['common']|arms[name]
        if (r['status']!='complete' or r['steps']!=7200 or r['config']!=want
                or not r['first_exposure_sha256'] or r['scene_exposures']<=0):
            raise ValueError(f'Unfrozen training recipe {name}')
        witnesses[name]={'seed':want['seed'],'init':want['init'],'first_exposure_sha256':r['first_exposure_sha256'],
                         'scene_exposures':r['scene_exposures'],'training_receipt_sha256':sha(path)}
    cols=('seed','init','first_exposure_sha256','scene_exposures')
    for s in (1,2,3):
        a,b=(witnesses[f'{p}-s{s}'] for p in SCORE_GROUPS)
        if any(a[c]!=b[c] for c in cols):
            raise ValueError(f'Training arms did not use identical s{s} exposure/start/seed')
    if len({witnesses[f'rank-levels-s{s}']['seed'] for s in (1,2,3)})!=3:
        raise ValueError('The preregistered three independent seeds are missing')
    return {'recipe_sha256':sha(RECIPES),'arms':witnesses}


def read_scores(public):
    recipes=verify_recipe()
    t=public['tokens']
    slots={x:i for i,x in enumerate(t)}
    universe=set(t)
    results={}
    provenance={}
    plan_identity={}
    for v in PROTOCOLS:
        root=SCORE_ROOT/v
        receipt=root/'complete.json'
        d=read(receipt)
        token_file=root/'tokens.npy'
        receipt_tokens=decode(np.load(token_file,allow_pickle=False))
        if ((d['status'],d['protocol'],d['split'],d['scenes'],d['full_split_count'],d['full_split_covered'])!=
              ('complete',v,'TUNE',17475,17475,True)
             or d['per_scene_value_unit']!='0_to_1' or d['value_unit']!='percentage_points'
             or not set(ARMS).issubset(d['models']) or d['tokens_sha256']!=sha(token_file)
             or receipt_tokens.shape!=t.shape or set(receipt_tokens)!=universe):
            raise ValueError('Different native TUNE scoring population, completeness or unit')
        array=np.empty((len(ARMS),len(t)),dtype=np.float64)
        files={}; basis_logs=None
        for i,model in enumerate(ARMS):
            p=root/model/'per-scene.csv.gz'
            expected=d['models'][model]['files_sha256']['per-scene.csv.gz']
            if sha(p)!=expected:
                raise ValueError(f'Frozen scene score bytes disagree in {v} {model}')
            pred=d['predictions'][model]
            identity=Path(pred['file'])
            if (identity!=TRAIN_ROOT/model/'TUNE-plans.json' or pred['source_scene_count']!=17475
                    or (model in plan_identity and plan_identity[model]!=pred['sha256'])):
                raise ValueError('Native protocols must score the same frozen submitted trajectory')
            plan_identity[model]=pred['sha256']
            files[model]={'score_file_sha256':expected,'shared_across_protocols_prediction_sha256':pred['sha256']}
            seen=set(); logs={}
            with gzip.open(p,'rt',encoding='utf-8',newline='') as file:
                reader=csv.DictReader(file)
                fields=set(reader.fieldnames or ())
                if not {'token','score'}.issubset(fields) or (v=='v2' and not {'two_frame_extended_comfort','pdm_score','log_name','start_time'}.issubset(fields)):
                    raise ValueError(f'Unrecognized official row schema {v}')
                for row in reader:
                    token=row['token']
                    if token in seen or token not in slots:
                        raise ValueError('Missing or duplicate matched score token')
                    score=float(row['score'])
                    if not np.isfinite(score) or not -1e-12<=score<=1+1e-12:
                        raise ValueError('The native score column must be finite in 0–1')
                    slot=slots[token]
                    array[i,slot]=100*score
                    seen.add(token)
                    if v=='v2':
                        log=row['log_name']; start=float(row['start_time'])
                        if not np.isfinite(start) or log!=public['logs'][slot]:
                            raise ValueError('The official v2 log or time does not agree with the feature row')
                        logs[token]=(log,start)
            if seen!=universe:
                raise ValueError('Every score file must fully cover all 17,475 tokens')
            if v=='v2':
                if basis_logs is not None and logs!=basis_logs:
                    raise ValueError('Frozen v2 trajectories disagree on their shared temporal association')
                basis_logs=logs
        results[v]={'rank':array[:3],'hard':array[3:],'delta':array[:3]-array[3:]}
        provenance[v]={'protocol':v,'complete_sha256':sha(receipt),'rows':len(t),'files':files,
            'official_outcome_column':'score','training_policy_cohorts_sha256':d['source_sha256'],
            'feature_and_score_sessions_match':True if v=='v2' else None,
            'cross_frame_EC':v=='v2','paired_source_prediction_digests_matched':True}
    return results,{'recipes':recipes,'scorecards':provenance}


def hash_key(*part):
    return hashlib.sha256('|'.join(map(str,part)).encode('utf-8')).digest()


def folds_for(sessions):
    names=sorted(set(sessions),key=lambda s:(hash_key('conditional-supervision-fold-v1',s),s))
    if len(names)!=32:
        raise ValueError('Whole-recording analysis must have exactly 32 source strata')
    return {s:i%FOLDS for i,s in enumerate(names)}


def shuffle_within(tokens,sessions,c):
    perm=np.empty(len(tokens),dtype=int)
    for session in sorted(set(sessions)):
        ix=np.flatnonzero(sessions==session)
        destination=sorted(ix,key=lambda k:tokens[k])
        source=sorted(ix,key=lambda k:(hash_key('conditional-supervision-null-v1',BOOT_SEED,session,tokens[k]),tokens[k]))
        perm[destination]=source
    if len(set(perm))!=len(tokens) or not (sessions==sessions[perm]).all():
        raise RuntimeError('Permutation must preserve every recording and cannot access outcomes')
    return c[perm]


def ridge(train_x,train_y,test_x):
    mean=train_x.mean(0)
    std=train_x.std(0)
    std=np.where(std==0.,1.,std)
    a=(train_x-mean)/std
    y0=float(train_y.mean())
    gram=(a.T@a)/len(a)+LAMBDA*np.eye(a.shape[1])
    b=np.linalg.solve(gram,a.T@(train_y-y0)/len(a))
    return y0+((test_x-mean)/std)@b


def crossfit(d,y,foldmap):
    x=d['X']; c=d['C']
    sessions=d['sessions']; tokens=d['tokens']
    fold=np.asarray([foldmap[s] for s in sessions])
    null=shuffle_within(tokens,sessions,c)
    a=np.empty((len(y),3)); rec=[]
    for f in range(FOLDS):
        tr=fold!=f; te=~tr
        st=set(sessions[tr]);sv=set(sessions[te])
        if st&sv or (len(st),len(sv))!=(24,8) or not te.any() or not tr.any():
            raise ValueError('No source recording may cross the training and held-out fit boundary')
        for ix,v in enumerate((x,np.column_stack((x,c)),np.column_stack((x,null)))):
            a[te,ix]=ridge(v[tr],y[tr],v[te])
        rec.append({'fold':f,'fit_recordings':sorted(st),'heldout_recordings':sorted(sv),
                    'fit_scenes':int(tr.sum()),'heldout_scenes':int(te.sum())})
    return a,fold,null,rec


def resample(sessions):
    names,inv,counts=np.unique(sessions,return_inverse=True,return_counts=True)
    if len(names)<2:
        raise ValueError('Need multiple honest recording groups')
    rng=np.random.default_rng(BOOT_SEED)
    draws=rng.multinomial(len(names),np.ones(len(names))/len(names),size=DRAWS)
    return names,inv,counts,draws


def block(inv,n,x):
    return np.bincount(inv,weights=np.asarray(x,dtype=float),minlength=n)


def interval(values):
    good=np.isfinite(values)
    return {'ci95':np.quantile(values[good],[.025,.975]).tolist() if good.any() else None,
            'valid_recording_bootstrap_draws':int(good.sum())}


def metric(values,draw):
    return {'mean':float(values),**interval(draw)} if values is not None else {'mean':None,**interval(draw)}


def compare_groups(y,g,sessions,rank,hard):
    names,inv,n,draws=resample(sessions)
    size=len(names)
    total=draws@n
    by={}
    views=[]
    for st in (False,True):
        use=g==st
        n0=block(inv,size,use)
        ys=block(inv,size,y*use)
        weights=draws@n0
        mean=np.divide(draws@ys,weights,out=np.full(len(draws),np.nan),where=weights>0)
        avg=float(ys.sum()/n0.sum()) if n0.sum() else None
        by[f'g{int(st)}']={'scenes':int(use.sum()),'recordings':int((n0>0).sum()),
                          'paired_rank_minus_hard_pp':metric(avg,mean),
                          'scores_pp':{'rank_levels':float(np.mean(rank[use])) if use.any() else None,
                                       'hard_regression':float(np.mean(hard[use])) if use.any() else None}}
        views.append((avg,mean))
    diff=float(views[1][0]-views[0][0]) if all(x[0] is not None for x in views) else None
    x=g*y
    z=-(~g).astype(float)*y
    p=draws@block(inv,size,x)/total
    q=draws@block(inv,size,z)/total
    delta1=float(x.mean());delta2=float(z.mean())
    point=min(delta1,delta2)
    return {**by,'interaction_g1_minus_g0_pp':metric(diff,views[1][1]-views[0][1]),
            'pure_means_pp':{'rank_levels':float(rank.mean()),'hard_regression':float(hard.mean())},
            'stronger_pure_by_point_mean':'rank_levels' if y.mean()>=0 else 'hard_regression',
            'privileged_uplift_pp':{'vs_hard_regression':metric(delta1,p),'vs_rank_levels':metric(delta2,q),
                                    'vs_stronger_pure':metric(point,np.minimum(p,q))},
            'recordings':{name:{'scenes':int(n[z0]),'g1_scenes':int(np.sum(g[inv==z0])),
                   'paired_rank_minus_hard_pp':float(y[inv==z0].mean())} for z0,name in enumerate(names)}}


def compare_mse(d,y,pred):
    sq=(y[:,None]-pred)**2
    names,inv,n,draws=resample(d['sessions'])
    size=len(names); total=draws@n
    s=np.column_stack([block(inv,size,sq[:,j]) for j in range(3)])
    trial=(draws@s)/total[:,None]
    val=sq.mean(0)
    return {'unit':'percentage_points_squared','ridge_penalty':LAMBDA,'intercept_penalized':False,
            'normalization':'population sd of fit recordings only; constant feature centered to 0',
            'recording_bootstrap_reuses_oof_predictions':True,
            'baseline':metric(float(val[0]),trial[:,0]),'plus_C':metric(float(val[1]),trial[:,1]),
            'plus_permuted_C':metric(float(val[2]),trial[:,2]),
            'improvement_baseline_minus_C':metric(float(val[0]-val[1]),trial[:,0]-trial[:,1]),
            'null_improvement_baseline_minus_permuted_C':metric(float(val[0]-val[2]),trial[:,0]-trial[:,2]),
            'real_minus_null_improvement':metric(float(val[2]-val[1]),trial[:,2]-trial[:,1])}


def subset(panel,row):
    return {k:panel[k][row] for k in ('tokens','sessions','C','g','X')}


def study(panel,rank,hard,foldmap):
    a,b=rank.mean(0),hard.mean(0)
    y=(rank-hard).mean(0)
    pred,fold,null,layout=crossfit(panel,y,foldmap)
    group=compare_groups(y,panel['g'],panel['sessions'],a,b)
    null_groups=compare_groups(y,null>.05,panel['sessions'],a,b)
    return {'scenes':len(y),'recordings':len(set(panel['sessions'])),
            'group_analysis':group,'fixed_within_recording_permutation':{'only_permuted_C_and_g':True,
               'algorithm':'source SHA order of token within recording; destination token ascending',
               'interaction_g1_minus_g0_pp':null_groups['interaction_g1_minus_g0_pp'],
               'privileged_uplift_pp':null_groups['privileged_uplift_pp']},
            'seedwise_average_rank_minus_hard_pp':(rank-hard).mean(1).tolist(),
            'ridge_oof_mse':compare_mse(panel,y,pred),'folds':layout},(y,pred,fold,null)


def source_agreement(native,public,at,other):
    g1,g2=native['g'],public['g'][at]
    names,inv,n,draw=resample(native['sessions'])
    agrees=(g1==g2)
    trials=(draw@block(inv,len(names),agrees))/(draw@n)
    table=[[int(np.sum((g1==a)&(g2==b))) for b in (False,True)] for a in (False,True)]
    native_recordings=set(native['sessions'])
    remaining_recordings=set(public['sessions'][other])
    return {'shared_tokens':len(at),'remaining_public_tokens':int(other.sum()),'shared_recordings':len(names),
            'agreement_g':metric(float(agrees.mean()),trials),'joint_counts_native0_1_public0_1':table,
            'C_mean_absolute_difference_fraction':float(np.mean(abs(native['C']-public['C'][at]))),
            'remaining_public_tokens_shared_recordings':len(native_recordings & remaining_recordings),
            'remaining_public_tokens_distinct_recordings':len(remaining_recordings-native_recordings)}


def gate(result):
    panel={k:result[k]['v2'] for k in ('native48','public48')}
    gpub=panel['public48']['group_analysis']['privileged_uplift_pp']['vs_stronger_pure']
    def positive(num):
        return num is not None and num>0
    inspect={}
    for k,value in panel.items():
        group=value['group_analysis']
        inspect[f'{k}_positive_high_C_interaction']=positive(group['interaction_g1_minus_g0_pp']['mean'])
        for arm in ('rank_levels','hard_regression'):
            inspect[f'{k}_positive_privileged_vs_{arm}']=positive(group['privileged_uplift_pp']['vs_'+arm]['mean'])
    inspect.update(public48_v2_point_at_least_dot25=gpub['mean']>=MIN_GAIN,
                   public48_v2_ci_lower_positive=gpub['ci95'] is not None and gpub['ci95'][0]>0,
                   public48_v2_C_correct_oof_direction=positive(panel['public48']['ridge_oof_mse']['improvement_baseline_minus_C']['mean']))
    return {'status':'RESCORE_FULL_TUNE_EC' if all(inspect.values()) else 'STOP_CONDITIONAL_BRANCH',
            'protocol_of_gate':'v2 one-stage, existing pure policy two-frame EC',
            'predeclared_checks':inspect,'pass':all(inspect.values()),'min_stronger_pure_uplift_pp':MIN_GAIN,
            'mandatory_next_if_pass':'Three independently pre-frozen seed hybrids must be rescored over complete TUNE with adjacent-frame EC',
            'train_authorized_by_this_receipt':False,'EC_replayed_in_this_receipt':False}


def analysis(hash_workers=4):
    start=monotonic()
    panels,common,other,verified=feature_seal(FEATURES,hash_workers)
    # The frozen outcomes are not touched above this boundary.
    dst=OUT
    if dst.exists():
        raise FileExistsError(dst)
    dst.parent.mkdir(parents=True,exist_ok=True)
    work=dst.with_name(f'.{dst.name}-{uuid4().hex}')
    work.mkdir()
    save(work/'reveal.json',{'status':'THREE_FULL_FEATURE_PANELS_REPLAYED_AND_BOUND_BEFORE_SCORE_OPEN',
                             **verified,'revealed_utc':utc()})
    score,identity=read_scores(panels['public48'])
    pub=panels['public48']; pi={x:i for i,x in enumerate(pub['tokens'])}
    foldmap=folds_for(pub['sessions'])
    other_ix=np.flatnonzero(other)
    cohorts={**panels,'public48_independent16963':subset(pub,other_ix)}
    stats={}; arrays={}
    for name,d in cohorts.items():
        ix=np.asarray([pi[t] for t in d['tokens']])
        stats[name]={}
        for k in ('tokens','sessions','C','g'):
            arrays[f'{name}_{k}']=d[k]
        for version,v in score.items():
            report,vectors=study(d,v['rank'][:,ix],v['hard'][:,ix],foldmap)
            stats[name][version]=report
            arrays[f'{name}_{version}_paired_seed_delta_pp']=v['delta'][:,ix]
            for field,val in zip(('Y_pp','pred_pp','fold','permuted_C'),vectors,strict=True):
                arrays[f'{name}_{version}_{field}']=val
    decision=gate(stats)
    save(work/'statistics.json',{'cohorts':stats,'source_consistency':source_agreement(panels['native48'],pub,common,other),
         'v1':{'what':'native separable PDMS','diagnostic_is_mix_of_fixed_policies':True},
         'v2':{'what':'native full one-stage ePDMS including existing-pure-policy two-frame EC',
               'diagnostic_is_mix_of_fixed_policies':False,'cross_frame_requires_actual_mixed_replay':True},
         'group_gate':'C>0.05 in native fraction units','reported_Y_unit':'percentage_points',
         'fold_domain':'conditional-supervision-fold-v1','fold_sha_sorted_round_robin':foldmap,
         'fit_recordings_per_fold':24,'holdout_recordings_per_fold':8,'seed':BOOT_SEED,'resamples':DRAWS,
         'analysis_outcome_columns':['token','score','log_name','start_time'],'attempted_TEST_SCORING':False,
         'gate':decision,'measured_seconds':monotonic()-start})
    np.savez_compressed(work/'heldout-recording-predictions.npz',**arrays)
    save(work/'complete.json',{'status':'CONDITIONAL_SUPERVISION_NATIVE_TUNE_ANALYSIS_COMPLETE','split':'TUNE',
         'rows':{'native48':512,'native64':512,'public48':17475,'public48_independent16963':16963},
         'contracts':verified,'score_provenance':identity,'gate':decision,
         'artifact_sha256':{name:sha(work/name) for name in ('reveal.json','statistics.json','heldout-recording-predictions.npz')},
         'analyzer_source_sha256':sha(Path(__file__)),'created_at_utc':utc()})
    work.rename(dst)
    print(f'Sealed static feature diagnostics and native TUNE outcomes analyzed: {decision["status"]}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='store_true',required=True,help='Open the official score CSVs strictly after full feature seal validation')
    p.add_argument('--hash-workers',type=int,default=4)
    args=p.parse_args()
    if not 1<=args.hash_workers<=8:
        p.error('--hash-workers must be 1 to 8')
    analysis(args.hash_workers)


if __name__=='__main__':
    main()
