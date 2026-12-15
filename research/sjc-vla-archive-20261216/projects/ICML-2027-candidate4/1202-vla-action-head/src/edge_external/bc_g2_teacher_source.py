"""Authenticate the frozen G2 teacher's licensed TUNE and recorded/offset TRAIN supervision."""

import csv
import gzip
from pathlib import Path
import re

import numpy as np

from gtrs_teacher_source import TASK, digest, read, utc, verify, write

OUT=TASK/'runtime/edge-external/bc-g2-teacher-continuation'
PLAN=OUT/'source-bound.json'
BC=TASK/'runtime/edge-target-explore/bc-expansion'
RAW=TASK/'runtime/corpus-raw'
REF=TASK/'delivery/edge-g2-94-92/verification.json'
UPSTREAM=TASK.parents[1]/'Alpamayo/1127-batch4-edge-navsim-posttraining'
TUNE=UPSTREAM/'selection/evaluations/g2/epoch-004/TUNE/seed-20261121'
INDEX=UPSTREAM/'selection/index'
EXPERT=TASK/'runtime/edge-expert-distill'
SHIFT=TASK/'runtime/edge-source-recovery'
BASE=TASK/'runtime/edge-full-controls/source-v1'
FAMILY=re.compile(r'\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2}_veh-\d+')
COUNTS={'TUNE':17475,'TRAIN-expert':5120,'SimScale-FIT-moved':2048}
SEEDS=(270991,270992,270993)
LR=.000032
BATCH=32


def raw(split,field):
    return np.load(RAW/split/(field+'.npy'),mmap_mode='r',allow_pickle=False)


def recording(value):
    match=FAMILY.search(value)
    if not match:
        raise ValueError(f'Unresolved source recording: {value}')
    return match.group()


def tune_rows(bc):
    receipt=read(TUNE/'accepted.json')
    spec=read(TUNE/'identity.json')
    expected=read(REF)['backbone']
    if (spec!=receipt['identity'] or spec['checkpoint']!=expected['checkpoint']
            or spec['group']!='g2' or spec['seed']!=20261121 or spec['split']!='TUNE'
            or spec['optimizer_step']!=5268 or spec['candidates']!=1 or spec['epoch']!=4):
        raise ValueError('Wrong source expert checkpoint, sampler, split, or checkpoint path')
    verify(INDEX/'TUNE.json',spec['observation_sha'])
    manifest=read(INDEX/'TUNE.json')
    local_plan=TASK/bc['tune_plan']['path']
    verify(local_plan,bc['tune_plan']['sha256'])
    digest_plan=read(local_plan)
    g2=digest_plan['checkpoint']
    weights=Path(spec['checkpoint'])/'model.safetensors'
    if (g2['checkpoint']!=spec['checkpoint'] or g2['train_steps']!=spec['optimizer_step']
            or g2['group']!=spec['group'] or expected['weights_sha256']!=g2['files'][str(weights)]['sha256']):
        raise ValueError('Different G2 features and teacher full checkpoint weights')
    # Exact original raw camera source and frame position for every token, not merely token set overlap.
    raw_plan=TASK/'runtime/raw_vlm_causal_v1/TUNE'
    frozen=read(raw_plan/'plan.json')
    physically={}
    for chunk in frozen['chunks']:
        path=raw_plan/(chunk['name']+'.json')
        verify(path,chunk['sha256'])
        for row in read(path):
            physically[row['token']]=(row['log_name'],row['frame_index'])
    if len(manifest)!=COUNTS['TUNE'] or len(physically)!=COUNTS['TUNE'] or any(physically[t]!=(log,index) for t,log,index in manifest):
        raise ValueError('Teacher and causal six-camera source differ in original raw frame position')
    original={}
    bits={}
    for index,p in enumerate(sorted((TUNE/'pred').glob('*.npz'))):
        with np.load(p,allow_pickle=False) as z:
            tokens=z['token'].astype(str).tolist()
            values=z['plan']
            if (tokens!=[r[0] for r in manifest[index*32:(index+1)*32]]
                    or int(z['seed'])!=spec['seed'] or values.shape!=(len(tokens),8,3)
                    or not np.isfinite(values).all() or np.max(abs(values[...,2]))>np.pi+1e-5):
                raise ValueError('Unexpected source sample order, seed, horizon, or invalid yaw')
            if set(tokens).intersection(original):
                raise ValueError('Teacher archive has a duplicate token')
            original.update(zip(tokens,values.astype(np.float32),strict=True))
        bits[p.name]=digest(p)
    requested=raw('TUNE','token').astype(str).tolist()
    if len(requested)!=len(original) or set(requested)!=set(original):
        raise ValueError('Missing submitted G2 source poses')
    return np.stack([original[t] for t in requested]), bits, expected, requested, set(recording(log) for _,log,_ in manifest)


def source_episode_pair():
    r=read(EXPERT/'roster-verified.json')
    roster=EXPERT/'source-roster.json'
    verify(roster,r['roster'])
    manifest=read(roster)
    fit=EXPERT/'features'
    binding=read(fit/'complete.json')
    state=fit/'state.npz'
    verify(state,binding['state_sha'])
    native=EXPERT/'capture/commands.npz'
    acceptance=read(native.with_name('complete.json'))
    verify(native,acceptance['commands'])
    if acceptance['arms'][0]!='G2-native-four-seconds' or r['teacher_seed']!=20261122:
        raise ValueError('The clean 5,120 real frames need the original native G2 sequence')
    with np.load(state,allow_pickle=False) as x,np.load(native,allow_pickle=False) as y:
        tokens=x['tokens'].astype(str)
        manifest_index={s['token']:s['a_index'] for s in manifest}
        t=tokens.tolist()
        if (set(t)!=set(manifest_index) or y['tokens'].astype(str).tolist()!=t or len(t)!=COUNTS['TRAIN-expert']
                or not np.array_equal(x['a_indices'],y['a_indices'])
                or x['a_indices'].tolist()!=[manifest_index[item] for item in t]):
            raise ValueError('Clean-frame G2 native and logged demonstrated actions differ in membership')
        data={'teacher':y['poses'][:,0], 'logged':x['gt']}
    for name in ('z','query'):
        verify(fit/(name+'.npy'),binding['files'][name])
    return data,t,{recording(s['raw_path']) for s in manifest},[state,native,roster,fit/'complete.json',native.with_name('complete.json')]


def source_offsets():
    capture=SHIFT/'captures/fit'
    receipt=read(capture/'complete.json')
    roster=SHIFT/'rosters/fit.json'
    verify(roster,receipt['roster'])
    rows=read(roster)
    if not receipt['role']=='fit' or len(rows)!=COUNTS['SimScale-FIT-moved'] or any(row['role']!='fit' for row in rows):
        raise ValueError('Only source-only, actual moved SimScale FIT is authorized')
    reps={}
    for k in ('z','q','aux','gt','expert'):
        p=capture/(k+'.npy')
        verify(p,receipt['files'][k])
        reps[k]=np.load(p,mmap_mode='r',allow_pickle=False)
        if reps[k].shape[:2]!=(len(rows),2):
            raise ValueError('Broken paired original/offset time map')
    parent={r['parent'] for r in rows}
    moved=[r['moved']['token'] for r in rows]
    if len(parent)!=len(rows) or len(set(moved))!=len(moved):
        raise ValueError('Independent source recovery parent/token views changed')
    ranks=[capture/Path(name).with_suffix('.json') for name in receipt['parts']]
    if len(ranks)!=16 or any(read(p)['seed']!=20261122 for p in ranks):
        raise ValueError('The original source offset teacher seed is not 20261122')
    return {'teacher':np.asarray(reps['expert'][:,1]),'logged':np.asarray(reps['gt'][:,1])},moved,parent,{r['recording'] for r in rows},[roster,capture/'complete.json',*ranks]


def exclusion(source_tokens, source_families):
    reference=TASK/'runtime/edge-external/navsafe/freeze.json'
    ext=read(reference)
    official=TASK/'runtime/edge-local-consensus/control-audit/official/NAVHARD/native-navhard'
    hard=official/'same-epsilon-ungated/per-scene.csv.gz'
    receipt=read(official/'complete.json')
    verify(hard,receipt['models']['same-epsilon-ungated']['files_sha256'][hard.name])
    if receipt['scenes']!=5912 or receipt['groups']!=225:
        raise ValueError('NavHard full source membership failed')
    with gzip.open(hard,'rt') as f:
        rows=list(csv.DictReader(f))
    tests={'NAVTEST':(set(raw('TEST','token').astype(str)),set(raw('TEST','session').astype(str))),
           'NAVHARD':({r['token'] for r in rows},{recording(r['log_name']) for r in rows}),
           'NAVSAFE':({r['token'] for r in ext['rows']},{r['source_recording'] for r in ext['rows']})}
    outputs={split:{'target_tokens':len(ts),'target_recordings':len(ls),'shared_tokens':len(ts&source_tokens),
                    'shared_recordings':len(ls&source_families)} for split,(ts,ls) in tests.items()}
    if any(y['shared_tokens'] or y['shared_recordings'] for y in outputs.values()):
        raise ValueError(f'Training sources intersect a protected target: {outputs}')
    return outputs,[reference,hard,official/'complete.json']


def atomic_npz(path,**arrays):
    with path.with_suffix('.pending').open('wb') as d:
        np.savez(d,**arrays)
    path.with_suffix('.pending').replace(path)


def finalize():
    OUT.mkdir(exist_ok=True)
    if PLAN.is_file():
        raise FileExistsError('One immutable source continuation only')
    base=BC/'source-frozen.json'
    bc=read(base)
    tune,bits,identity,tokens,rec=tune_rows(bc)
    clean,ct,cr,cdeps=source_episode_pair()
    moved,mt,parent,mr,mdeps=source_offsets()
    fit_file=BASE/'fit-rows.npy'
    verify(fit_file,read(BASE/'complete.json')['files_sha256']['fit-rows.npy'])
    train_tokens=raw('TRAIN','token').astype(str)
    train_rec=raw('TRAIN','session').astype(str)
    fit=np.load(fit_file,allow_pickle=False)
    occupied=set(ct)|parent
    chosen=[int(i) for i in fit if train_tokens[i] not in occupied]
    qty=sum(COUNTS.values())
    common=np.random.default_rng(271856).permutation(chosen)[:qty]
    common_tokens=train_tokens[common]
    if len(common)!=qty or len(set(tokens)|set(ct)|set(mt)|set(common_tokens))!=2*qty:
        raise ValueError('The matched half of ordinary replay duplicated an active source observation')
    all_tokens=set(tokens)|set(ct)|set(mt)|set(common_tokens)|parent
    all_recordings=rec|cr|mr|set(train_rec[common])
    prohibited, hold = exclusion(all_tokens,all_recordings)
    if tune.shape!=(len(tokens),8,3):
        raise ValueError('Unsupported decoded expert horizon')
    teacher=np.concatenate((tune,clean['teacher'],moved['teacher'],raw('TRAIN','gt')[common]))
    recorded=np.concatenate((raw('TUNE','gt'),clean['logged'],moved['logged'],raw('TRAIN','gt')[common]))
    if teacher.shape!=recorded.shape or not np.isfinite(teacher).all() or not np.isfinite(recorded).all():
        raise ValueError('Unmatched actual target coordinates')
    packed=OUT/'targets.npz'
    atomic_npz(packed,teacher=teacher.astype(np.float32),recorded=recorded.astype(np.float32),replay_indices=common,
               tokens=np.concatenate((tokens,ct,mt,common_tokens)))
    files=[base,REF,INDEX/'TUNE.json',TUNE/'accepted.json',TUNE/'identity.json',
           UPSTREAM/'selection/code/generation.py',UPSTREAM/'selection/code/visuals.py',
           TASK/'src/edge_backbone/sft.py',fit_file,*cdeps,*mdeps,*hold]
    count={'total':2*qty,'ordinary_replay':qty,**COUNTS}
    write(PLAN,{'status':'FROZEN_MATCHED_TWO_ARMS_WITH_AUTHORIZED_ORIGINAL_TUNE_TRAINING',
                'created_utc':utc(),'source_files':{str(x):digest(x) for x in files},
                'g2_checkpoint':identity,'upstream_TUNE_seed':20261121,'project_clean_TRAIN_seed':20261122,
                'source_SimScale_capture_seed':20261122,
                'readonly_original_npz_chunks':bits,'exposures_per_seed':count, 'epochs':1,'batch':BATCH,
                'paired_updates':(2*qty+BATCH-1)//BATCH,'learning_rate':LR,'student_seeds':SEEDS,
                'same_seed_optimizer_proof':bc['seed_initial'],'teacher_and_recorded_targets':digest(packed),
                'zero_target_overlap':prohibited,'target_yaw_and_timing':'ego-relative x y yaw; source expert 10 Hz subsampled indices 4,...,39 to .5,...,4s; existing recorded paths on same time grid',
                'camera':'same checkpoint-5268 canonical G2 (upstream g2 selects wide=False), five original physical cameras plus true front telecrop, unchanged causal four frame anchor and 500 ms history.'})
    print(count,prohibited,flush=True)


if __name__=='__main__':
    finalize()
