"""Freeze each Qwen family on its own full TUNE and infer every frozen head."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

import numpy as np
import torch

import score_navsim as native
from features_data import TASK
from features_pack import sha
from infer_policies import load_policy
from qwen_backbone import EXPECTED_SHA, REVISION

ROOT = TASK / 'runtime/qwen_final_v1'
CORPUS = TASK / 'runtime/qwen_backbone_corpus'
FEATURES = TASK / 'runtime/qwen_backbone_full'
BINDING_SHA = native.digest(native.BINDING)
POLICY = {'input_width':2560,'width':192,'depth':2,'ego_only':False}
FAMILIES = {
    'scratch':{'stage':'scratch','trials':10,'seeds':(270781,270782),'objectives':('distill','hard_regression','levels','rank_levels','single_level')},
    'grid':{'stage':'comparison','trials':12,'seeds':(270691,270692,270693),'objectives':('hard_regression','levels','rank_levels','single_level')},
}
LABELS = ('rank_levels','single_level')
OBS_FILES = {f'{key}.npy' for key in ('token','index','z','mask','aux')} | {'complete.json'}


def local(path):
    path=Path(path).resolve()
    for name in ('runtime','results','records'):
        base=TASK/name
        if path.is_relative_to(base) and path!=base and path.relative_to(base).parts[0].startswith(('qwen_final','qwen-final','qwen_backbone_finalgate')):
            return path
    raise ValueError('Use a task-local qwen_final* or qwen_backbone_finalgate* path')


def read(path):
    return json.loads(Path(path).read_bytes(),object_pairs_hook=native.unique_object)


def store(path,data):
    with Path(path).open('x') as handle:
        json.dump(data,handle,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2); handle.write('\n')


@contextmanager
def staged(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists(): raise FileExistsError(path)
    temp=path.with_name(f'.{path.name}-{uuid4().hex}')
    temp.mkdir()
    try:
        yield temp
        temp.rename(path)
    finally:
        if temp.exists(): shutil.rmtree(temp)


def world_binding(split):
    raw=native.BINDING.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=BINDING_SHA:
        raise ValueError('Official scoring binding changed during this run')
    return native.load_cohort(raw,split)


def exact_token_width(split):
    return {16:450,17:5462} if split=='NAVHARD' else {16:native.COUNT[split]}


def check_feature_plan(split,doc,features):
    folder=features/split; path=folder/'plan.json'; profile=read(path)
    if (sha(path)!=doc['representation_sha256'] or profile['supervised'] is not False or profile['split']!=split
            or profile['tokens']!=64 or profile['width']!=2560 or profile['engineering']!=doc['engineering']):
        raise ValueError(f'{split} corpus does not bind to the observation-only 2560-wide feature plan')
    source=TASK/'runtime/raw_vlm_causal_v1'/split/'plan.json'
    if (Path(profile['source_plan']['path']).resolve()!=source or sha(source)!=profile['source_plan']['sha256']):
        raise ValueError('Underlying causal manifest changed')
    base=profile['backbone']
    if (base['repo']!='Qwen/Qwen-Drive-1.0-4B' or base['revision']!=REVISION or base['observed_width_from_config']!=2560
            or base['files']['model.safetensors']['sha256']!=EXPECTED_SHA):
        raise ValueError('Unexpected source Qwen 4B VLM/revision/hidden width')
    for name,d in profile['source_code'].items():
        if sha(TASK/'src'/name)!=d:
            raise ValueError(f'Committed Qwen feature source changed: {name}')
    for item in profile['chunks']:
        chunk=read(folder/item['name']/'complete.json')
        if (chunk['plan_sha256'],chunk['count'],chunk['input_sha256'],chunk['width'],chunk['key_count']) != (
                doc['representation_sha256'],item['count'],item['sha256'],2560,723):
            raise ValueError('Qwen VLM block is not bound to the strict released 723-key front-only weights')
    return {'representation_sha256':sha(path),'causal_manifest_sha256':sha(source),'backbone':base,'chunks':len(profile['chunks'])}


def corpus_identity(corpus,split,features=FEATURES,*,smoke=False,hash_arrays=False):
    folder=corpus/split; receipt=folder/'complete.json'; doc=read(receipt)
    expected=native.COUNT[split]; count=doc['rows']; scope=world_binding(split)
    if ((doc['split'],doc['width'],doc['shape'],doc['engineering'],doc['is_full'],doc['adapters_loaded']) != (
            split,2560,[64,2560],smoke,not smoke,False) or not count>0 or (not smoke and count!=expected)):
        raise ValueError(f'Unexpected Qwen {split} corpus receipt')
    if split!='TRAIN' and ({p.name for p in folder.iterdir()}!=OBS_FILES or doc['retains_training_gt_for_existing_BC_loss_only'] is not False):
        raise ValueError(f'Qwen {split} may expose only committed observations')
    arrays={key:np.load(folder/f'{key}.npy',mmap_mode='r',allow_pickle=False) for key in ('token','index','z','mask','aux')}
    if any(array.shape!=shape or (dtype and array.dtype!=np.dtype(dtype)) for array,shape,dtype in (
            (arrays['z'],(count,64,2560),'uint16'),(arrays['mask'],(count,64),'bool'),(arrays['aux'],(count,24),'float32'),
            (arrays['index'],(count,),'int64'),(arrays['token'],(count,),None))):
        raise ValueError(f'Malformed one-observation feature arrays: {split}')
    tokens=arrays['token'].tolist(); counts=dict(Counter(map(len,tokens)))
    if (arrays['token'].dtype.kind!='U' or len(set(tokens))!=count or len(set(arrays['index']))!=count or set(tokens)-scope.keys()
            or not smoke and (set(tokens)!=set(scope) or counts!=exact_token_width(split))
            or not arrays['mask'][:,:52].all() or not np.isfinite(arrays['aux']).all()
            or hashlib.sha256(arrays['token'].tobytes()).hexdigest()!=doc['token_sha256']):
        raise ValueError(f'Unexpected or altered normal-width scene key membership for {split}')
    if split=='NAVHARD':
        group=native.load_mapping(native.HARD_MAPPING.read_bytes(),dict.fromkeys(tokens),scope)
        if len(group)!=(1 if smoke else 225) and (not smoke or count>2):
            raise ValueError('NavHard features must retain exact official complete groups')
    if hash_arrays:
        files={name:sha(folder/name) for name in sorted(OBS_FILES if split!='TRAIN' else (x.name for x in folder.iterdir()))}
    else:
        files={'token.npy':sha(folder/'token.npy'),'index.npy':sha(folder/'index.npy'),'complete.json':sha(receipt)}
    feature=check_feature_plan(split,doc,features)
    return doc,tokens,{'count':count,'tokens_key_lengths':counts,'files_sha256':files,**feature}


def resource_table(path,tokens):
    data=read(path)
    if not isinstance(data,dict) or set(data)!=set(tokens):
        raise ValueError(f'Predictions do not have all required original scene keys: {path}')
    plans=np.asarray(list(data.values()))
    if plans.shape!=(len(tokens),8,3) or plans.dtype.kind not in 'iuf' or not np.isfinite(plans).all():
        raise ValueError(f'A prediction is not a precisely one 8x3 ego-relative trajectory: {path}')


def provenance(path, receipt, step, signature):
    ckpt=torch.load(path,map_location='cpu',weights_only=True)
    if (ckpt['architecture'],ckpt['spec'],ckpt['step'],ckpt['provenance']) != (
            'continuous_actor',POLICY,step,{'method':'static-bank','visual':'qwen-drive-4b-front-only','representation_sha256':signature}):
        raise ValueError(f'Checkpoint model/source/step mismatch: {path}')
    if receipt['checkpoint_sha256']!=sha(path) or receipt['spec']!=POLICY:
        raise ValueError(f'Checkpoint envelope differs from training receipt: {path}')
    load_policy(path,'cpu')  # actual strict load into precisely the same head class used for inference


def exposure_record(r):
    values=tuple(r[k] for k in ('first_exposure_sha256','full_exposure_sha256','initial_sha256','scene_exposures'))
    for digest in values[:2]:
        if len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Malformed observed training exposure fingerprint')
    return values


def audit_exposure(path,kind,groups):
    source=read(path)
    if source['status']!='complete' or source['stage']!=FAMILIES[kind]['stage']:
        raise ValueError('Invalid matched exposure contract')
    digests={}
    for seed,trials in groups.items():
        nonobjective=[{key:value for key,value in r['recipe'].items() if key not in ('objective','pref_weight','name')}
                      for _,r in trials]
        if any(cfg!=nonobjective[0] for cfg in nonobjective[1:]):
            raise ValueError('Same-seed family changes non-objective training parameters')
        signatures={exposure_record(r) for _,r in trials}
        if len(signatures)!=1:
            raise ValueError('Same-seed objectives have unequal actual data exposure')
        [signature]=signatures; names={name for name,_ in trials}
        if 'signatures' in source:
            if tuple(source['signatures'][str(seed)])!=signature:
                raise ValueError('Threaded training pipeline did not publish this exposure signature')
        else:
            item=source['equal_seed_groups'][str(seed)]
            if set(item['trials'])!=names or [tuple(x) for x in item['signatures']]!=[signature]:
                raise ValueError('Qwen grid exposure receipt is inconsistent')
        digests[str(seed)]=dict(trials=sorted(names),first_exposure_sha256=signature[0],full_exposure_sha256=signature[1],
                                initial_sha256=signature[2],scene_exposures=signature[3])
    if set(source.get('signatures',source.get('equal_seed_groups',{})))!=set(digests):
        raise ValueError('Extra or missing seed groups in matched exposure')
    return digests


def warm_origin(cfg, train_meta, tune_meta):
    root=TASK/cfg['init']; document=read(root.parent/'complete.json')
    warm_recipe=TASK/'config/qwen-backbone-warm.json'; expected=read(warm_recipe)
    cases=[t for t in expected['trials'] if t['name']==root.parent.name]
    if len(cases)!=1:
        raise ValueError('Checkpoint warm init not registered')
    warm=expected['common']|cases[0]
    if (document['recipe_sha256']!=sha(warm_recipe) or document['recipe']!=warm or warm['seed']!=cfg['seed']-287
            or warm['stage']!='warm' or document['train']!=train_meta or document['tune']!=tune_meta
            or document['status']!='complete' or document['initial_sha256'] is not None
            or document['scene_exposures']!=2*warm['steps']*warm['pairs']):
        raise ValueError('Warm-start family/seed/source is not the registered Qwen checkpoint')
    provenance(root,document,warm['steps'],train_meta['representation_sha256'])
    return {'checkpoint':str(root),'sha256':sha(root),'training_sha256':sha(root.parent/'complete.json')}


def audit_tune(root,names,tokens,trial_info):
    results={}; proofs={}
    declared=read(root/'summary.json')
    if set(declared)!={'v1','v2'}:
        raise ValueError('Complete TUNE needs both native protocols')
    for v in ('v1','v2'):
        folder=root/v; path=folder/'complete.json'; receipt=read(path)
        if ((receipt['status'],receipt['protocol'],receipt['split'],receipt['scenes'],receipt['full_split_count'],
              receipt['full_split_covered'],receipt['binding_sha256'],receipt['groups'])!=('complete',v,'TUNE',17475,17475,True,BINDING_SHA,None)
            or receipt['source_sha256']!=sha(TASK/'src/score_policies.py') or set(receipt['models'])!=names
            or set(receipt['predictions'])!=names or receipt['models']!=declared[v]
            or receipt['value_unit']!='percentage_points'):
            raise ValueError(f'{v} TUNE score receipt lacks every model or official full denominator')
        saved=np.load(folder/'tokens.npy',allow_pickle=False)
        if (sha(folder/'tokens.npy')!=receipt['tokens_sha256'] or saved.dtype.kind!='U' or len(saved)!=17475
                or set(saved)!=set(tokens)):
            raise ValueError('TUNE score tokens differ from official ordered observations')
        errors=receipt['singleton_max_error_by_metric']
        if receipt['singleton_verified_scenes']<2 or not errors or max(errors.values())>=1e-6:
            raise ValueError('Underverified TUNE native scorer')
        for key,d in receipt['dependency_files_sha256'].items():
            if sha(Path(key))!=d:
                raise ValueError(f'Official TUNE dependency changed: {key}')
        for name in names:
            pred=receipt['predictions'][name]; source=trial_info[name]['tune_predictions']
            if (pred['file'],pred['sha256'],pred['source_scene_count'])!=(source['path'],source['sha256'],17475):
                raise ValueError('Scored TUNE forecasts differ from same-run frozen checkpoint forecasts')
            model=receipt['models'][name]; value=model['value']
            if not isinstance(value,(int,float)) or not 0<=value<=100:
                raise ValueError('Missing official finite native TUNE score')
            expected_files={'per-scene.csv.gz'} | ({'states.npy'} if v=='v2' else set())
            if set(model['files_sha256'])!=expected_files:
                raise ValueError('Missing official per-scene TUNE observations')
            for field,d in model['files_sha256'].items():
                if sha(folder/name/field)!=d:
                    raise ValueError('Changed native TUNE output file')
            counts=model['metric_counts']
            if not counts or any(not isinstance(n,int) or not 0<=n<=17475 for n in counts.values()):
                raise ValueError('TUNE metric denominator is missing')
            with gzip.open(folder/name/'per-scene.csv.gz','rt',newline='') as stream:
                table=csv.DictReader(stream); raw_counts={key:0 for key in counts}; raw_tokens=[]; q=[]
                for row in table:
                    raw_tokens.append(row['token']); q.append(float(row['score']))
                    for key in counts: raw_counts[key]+=bool(row[key])
            if (raw_counts!=counts or raw_tokens!=sorted(tokens) or not np.isfinite(q).all()
                    or abs(float(np.mean(q))*100-value)>2e-7):
                raise ValueError('Stored TUNE rows cannot reproduce the official scalar or per-metric denominator')
        proofs[v]={'receipt_sha256':sha(path),'token_sha256':receipt['tokens_sha256'],'scenes':17475,
                   'singleton_verified_scenes':receipt['singleton_verified_scenes'],'singleton_max_error':max(errors.values())}
        results[v]=receipt['models']
    return results,proofs


def freeze(args):
    root=local(args.root); kind=args.family; family=FAMILIES[kind]
    recipe=TASK/f'config/qwen-backbone-{kind}.json'; run=TASK/f'runtime/qwen_backbone_{kind}'
    result=TASK/f'results/qwen-{kind}-tune'
    settings=read(recipe); names={t['name'] for t in settings['trials']}
    if not (CORPUS/'TUNE/complete.json').is_file() or not (run/'matched-exposure.json').is_file() or not (result/'summary.json').is_file():
        raise FileNotFoundError(f'Still waiting for the registered Qwen {kind} training and full-TUNE receipts')
    if len(names)!=family['trials'] or settings['common']['stage']!=family['stage'] or settings['common']['engineering'] is not False:
        raise ValueError('Qwen grid declaration changed')
    train,_,train_meta=corpus_identity(CORPUS,'TRAIN')
    tune,tokens,tune_meta=corpus_identity(CORPUS,'TUNE')
    job_receipt=read(run/'receipt.json')
    if set(job_receipt['completed'])!=names or job_receipt['failures'] or Path(job_receipt['grid']).name!=recipe.name:
        raise ValueError('Missing formal training completion receipt')
    groups=defaultdict(list); model={}; warm_cache={}
    for row in settings['trials']:
        cfg=settings['common']|row; name=cfg['name']; folder=run/name; doc=read(folder/'complete.json')
        pred=folder/'TUNE-plans.json'; weights=folder/'weights.pt'
        if (doc['status'],doc['recipe'],doc['recipe_sha256'],doc['train'],doc['tune'],doc['scene_exposures']) != (
                'complete',cfg,sha(recipe),train,tune,2*cfg['steps']*cfg['pairs']):
            raise ValueError(f'Wrong recipe or matched training population: {name}')
        for file,d in doc['source_sha256'].items():
            if sha(TASK/'src'/file)!=d: raise ValueError(f'Altered Qwen training source: {file}')
        if cfg['init'] and cfg['init'] not in warm_cache:
            warm_cache[cfg['init']]=warm_origin(cfg,train,tune)
        initial=warm_cache.get(cfg['init'])
        if (kind=='scratch')!=(initial is None) or doc['initial_sha256']!=(initial['sha256'] if initial else None):
            raise ValueError(f'Invalid warm/source initialization: {name}')
        provenance(weights,doc,cfg['steps'],train['representation_sha256'])
        if sha(pred)!=doc['predictions_sha256']:
            raise ValueError('TUNE plans changed after training')
        resource_table(pred,tokens)
        groups[cfg['seed']].append((name,doc))
        model[name]={'name':f'{kind}--{name}','trial':name,'group':kind,'seed':cfg['seed'],'objective':cfg['objective'],
            'checkpoint_source':str(weights),'sha256':doc['checkpoint_sha256'],'train_receipt_sha256':sha(folder/'complete.json'),
            'tune_predictions':{'path':str(pred),'sha256':sha(pred)},'warm_origin':initial,'recipe':cfg}
    if (tuple(sorted(groups))!=family['seeds'] or any(set(r['recipe']['objective'] for _,r in entries)!=set(family['objectives'])
                                                     or len(entries)!=len(family['objectives']) for entries in groups.values())):
        raise ValueError('Did not freeze every prespecified objective and seed')
    matched=audit_exposure(run/'matched-exposure.json',kind,groups)
    native_results,proofs=audit_tune(result,names,tokens,model)
    for name,entry in model.items():
        entry['tune_native']={v:{'value':native_results[v][name]['value'],'metric_counts':native_results[v][name]['metric_counts']} for v in ('v1','v2')}
    selection=select_seeds(kind,list(model.values()))
    dest=root/'freeze'/kind
    with staged(dest) as stage:
        for row in model.values():
            target=f'{row["trial"]}.pt'; shutil.copyfile(row['checkpoint_source'],stage/target)
            if sha(stage/target)!=row['sha256']:
                raise ValueError('Copied immutable checkpoint does not match frozen TUNE forecast identity')
            (stage/target).chmod(0o400)
            row['checkpoint']=str(dest/target)
        store(stage/'models.json',list(model.values()))
        store(stage/'complete.json',{'status':'frozen_full_tune','group':kind,'selection':selection,'all_models':len(model),
             'primary_contrast':list(LABELS),'separate_families_no_cross_selection':True,
             'rule':['max full TUNE v2 ePDMS','max full TUNE v1 PDMS','lower registered seed'],
             'recipe_sha256':sha(recipe),'train_population':train_meta,'tune_population':tune_meta,'native_tune':proofs,
             'training_receipt_sha256':sha(run/'receipt.json'),'matched_exposure_sha256':sha(run/'matched-exposure.json'),
             'matched_exposure':matched,'models_sha256':sha(stage/'models.json'),'source_sha256':sha(Path(__file__))})
    print(f'Frozen all {len(model)} {kind} heads, one TUNE-only seed per objective',flush=True)


def select_seeds(kind,models):
    spec=FAMILIES[kind]; result={}
    if len(models)!=spec['trials'] or any(m['group']!=kind for m in models):
        raise ValueError('Seed selection must remain entirely within one registered experiment')
    for objective in spec['objectives']:
        arms=[r for r in models if r['objective']==objective]
        if tuple(sorted(r['seed'] for r in arms))!=spec['seeds']:
            raise ValueError('TUNE selection needs each registered seed')
        ranked=sorted(arms,key=lambda r:(-r['tune_native']['v2']['value'],-r['tune_native']['v1']['value'],r['seed']))
        result[objective]={'point':ranked[0]['name'],'ranked_seeds':[r['name'] for r in ranked]}
    return result


def frozen(root):
    models=[]; groups={}
    for kind,spec in FAMILIES.items():
        path=root/'freeze'/kind; doc=read(path/'complete.json'); rows=read(path/'models.json')
        if ((doc['status'],doc['group'],doc['all_models'],doc['models_sha256'],doc['recipe_sha256'])!=
                ('frozen_full_tune',kind,spec['trials'],sha(path/'models.json'),sha(TASK/f'config/qwen-backbone-{kind}.json'))
                or len(rows)!=spec['trials'] or {r['group'] for r in rows}!={kind}
                or doc['selection']!=select_seeds(kind,rows) or doc['primary_contrast']!=list(LABELS)
                or doc['source_sha256']!=sha(Path(__file__))):
            raise ValueError('Missing or inconsistent full frozen Qwen roster')
        for row in rows:
            ckpt=Path(row['checkpoint'])
            if ckpt.parent!=path or row['sha256']!=sha(ckpt):
                raise ValueError('Frozen Qwen weights changed after TUNE')
        groups[kind]={'frozen_receipt_sha256':sha(path/'complete.json'),'models_sha256':sha(path/'models.json'),
                      'selected_seeds_by_objective':doc['selection'],'primary_contrast':doc['primary_contrast']}
        models.extend(rows)
    if len(models)!=22 or len({r['name'] for r in models})!=22:
        raise ValueError('Formal roster requires 10 scratch and 12 grid heads')
    return models,groups


def infer(args):
    root=local(args.root); models,groups=frozen(root); split=args.split
    _,tokens,features=corpus_identity(CORPUS,split,hash_arrays=True)
    dest=root/'inference'/split
    with staged(dest) as stage:
        roster=stage/'models.json'
        store(roster,[{'name':row['name'],'checkpoint':row['checkpoint']} for row in models])
        command=[sys.executable,'-u','-B','src/infer_policies.py','--mode','launch','--corpus',str(CORPUS),'--split',split,
                 '--models',str(roster),'--out',str(stage/'plans'),'--devices',str(args.devices),'--batch',str(args.batch)]
        subprocess.run(command,cwd=TASK,check=True)
        generated=read(stage/'plans/complete.json')
        if (generated['split'],generated['policies'],generated['count'],generated['devices'],generated['observations']) != (
                split,22,len(tokens),args.devices,['z','mask','aux','token']):
            raise ValueError('Official inference stage failed observation-only and coverage checks')
        predictions={}
        for row in models:
            arm=row['name']; folder=stage/'plans'/arm; rec=read(folder/'complete.json'); pred=folder/f'{split}-plans.json'
            if (rec['status'],rec['name'],rec['split'],rec['count'],rec['checkpoint'],rec['state_sha256'],rec['predictions_sha256'])!= (
                    'complete',arm,split,len(tokens),row['checkpoint'],row['sha256'],sha(pred)):
                raise ValueError('Prediction is not an actual frozen checkpoint output')
            resource_table(pred,tokens)
            predictions[arm]={'path':str(dest/'plans'/arm/pred.name),'sha256':sha(pred),'state_sha256':row['sha256'],'count':len(tokens)}
        store(stage/'complete.json',{'status':'inferred_observation_only','split':split,'scenes':len(tokens),'models':predictions,
            'groups':groups,'observations':features,'inference_source_sha256':sha(TASK/'src/infer_policies.py'),
            'binding_sha256':BINDING_SHA,'device_count':args.devices,'launcher_sha256':sha(Path(__file__))})
    print(f'Accepted all {len(tokens)} {split} plans for 22 actual 2560-wide frozen heads',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('freeze');a.add_argument('--family',choices=FAMILIES,required=True)
    b=sub.add_parser('infer');b.add_argument('--split',choices=('TEST','NAVHARD'),required=True)
    b.add_argument('--devices',type=int,choices=(1,16),default=16);b.add_argument('--batch',type=int,default=256)
    for k in (a,b): k.add_argument('--root',type=Path,default=ROOT)
    args=p.parse_args(); {'freeze':freeze,'infer':infer}[args.command](args)


if __name__=='__main__':
    main()
