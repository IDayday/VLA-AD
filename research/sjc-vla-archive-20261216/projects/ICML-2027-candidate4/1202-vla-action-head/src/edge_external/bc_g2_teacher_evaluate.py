"""Score both fixed source continuation arms with their actual deployed readout."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from bc_g2_teacher_source import OUT, PLAN, SEEDS, TASK, digest, raw, read, verify, write

for folder in ('edge_evening','edge_target_explore','edge_waymo'):
    sys.path.insert(0, str(TASK/'src'/folder))
from anchor_actor import Actor
from anchor_explore import ROOT as PREVIOUS, package
from bc_modes import original_config
from readout import apply

MODES={'teacher':'bc-g2-teacher-adapted-a33','recorded':'bc-recorded-adapted-a33'}
BASE='initial-three-bc'
NAV=OUT/'official/TEST'
POLICIES=OUT/'policies'
FROZEN=OUT/'frozen-policy.json'
BC=TASK/'runtime/edge-evening/policies/anchor-bc-mean-joint-a33'
ACTOR=TASK/'src/edge_target_explore/anchor_actor.py'
WOD_SOURCE=TASK/'runtime/edge-waymo/extensions'


def bind(path):
    return {'path':str(path.relative_to(TASK)),'sha256':digest(path)}


def freeze():
    if FROZEN.is_file():
        lock=read(FROZEN)
        for path in lock['identities'].values():
            verify(TASK/path['path'],path['sha256'])
        return
    original=original_config()
    names={}
    for arm,mode in MODES.items():
        folder=POLICIES/mode
        folder.mkdir(exist_ok=True,parents=True)
        refs=[]
        for seed in SEEDS:
            trained=OUT/'trained'/arm/str(seed)
            checkpoint=trained/'weights.pt'
            acceptance=read(trained/'complete.json')
            verify(checkpoint,acceptance['weights'])
            if acceptance['identity']['smoke'] or acceptance['identity']['design']!=digest(PLAN):
                raise ValueError('The online readout requires the actual formal student')
            refs.append(bind(checkpoint))
        path=folder/'policy.json'
        write(path,{**original,'mode':mode,'reference_weights':refs})
        write(folder/'hug-entry.json',{'kind':'custom','method':mode,'plugin':str(ACTOR),
              'plugin_sha256':digest(ACTOR),'weights':str(path),'weights_sha256':digest(path)})
        names[mode]=bind(path)
    write(FROZEN,{'identities':names,'rule':original['rule'],'original':bind(BC/'policy.json'),
          'actor':bind(ACTOR),'training':bind(OUT/'trained/complete.json'),'source_design':bind(PLAN)})


@torch.inference_mode()
def export_nav():
    from physical_eval import assets
    freeze()
    lock=read(FROZEN)
    t,poses,_,scores,_=assets('TEST')
    ordered=raw('TEST','token').astype(str)
    pos={token:i for i,token in enumerate(ordered)}
    if len(t)!=12146 or set(t)!=set(pos):
        raise ValueError('Changed official NAVTEST roster')
    mapping=np.asarray([pos[key] for key in t])
    original=PREVIOUS/'NAVTEST/bc-mean-joint-a33.json'
    verify(original,read(original.with_name('exports.json'))['outputs']['bc-mean-joint-a33'])
    previous=read(original)
    baseline=np.asarray([previous[k] for k in t],dtype=np.float32)
    NAV.mkdir(parents=True,exist_ok=True)
    if len(previous)!=len(t):
        raise ValueError('Full actual fixed three-BC reference is required')
    paths={BASE:baseline}
    core=package().core
    for arm,mode in MODES.items():
        files=[]
        for seed in SEEDS:
            home=OUT/'trained'/arm/str(seed)
            receipt=read(home/'NAVTEST.json')
            verify(home/'NAVTEST.npy',receipt['predictions'])
            if receipt['rows']!=len(t) or receipt['weights']!=read(home/'complete.json')['weights']:
                raise ValueError('NAVSIM trajectory array has mismatched final student weights')
            files.append(np.load(home/'NAVTEST.npy',allow_pickle=False)[mapping])
        mean=core.decode(core.encode(torch.from_numpy(np.stack(files,axis=1))).mean(1)).numpy()
        paths[mode]=apply(np.concatenate((poses[:,:64],mean[:,None]),axis=1),scores,lock['rule'])
    files={}
    for mode,plans in paths.items():
        if plans.shape!=(len(t),8,3) or not np.isfinite(plans).all():
            raise ValueError('Incomplete actual blended NAVSIM command')
        path=NAV/f'{mode}.json'
        write(path,dict(zip(t.tolist(),plans.tolist(),strict=True)))
        files[mode]=digest(path)
    write(NAV/'exports.json',{'rows':len(t),'bound':digest(FROZEN),'files':files,'aliases':{k:k for k in files}})
    print('complete NAVTEST commands',files,flush=True)


@torch.inference_mode()
def bridge():
    from bc_expand import mapper
    from physical_eval import assets
    torch.set_num_threads(4)
    tokens,_,_,_,_=assets('TEST')
    frozen=read(FROZEN)
    coordinates=mapper('TEST')
    registered=np.asarray([0,161,1913,4921,10063,12145])
    selected=tokens[registered].tolist()
    lookup={tok:i for i,tok in enumerate(coordinates.tokens.astype(str))}
    aligned=np.asarray([lookup[token] for token in selected])
    obs=coordinates.gather(aligned)
    aux=np.asarray(raw('TEST','aux')[aligned])
    result={}
    for method,claim in frozen['identities'].items():
        model=Actor(TASK/claim['path'])
        known=read(NAV/f'{method}.json')
        as_export=np.asarray([known[key] for key in selected])
        direct=np.stack([model(obs['z'][i:i+1],obs['query'][i:i+1],torch.from_numpy(aux[i:i+1]))[0].numpy()
                         for i in range(len(selected))])
        errors=(np.abs(as_export-direct)).max(axis=(1,2))
        if max(errors)>.0001:
            raise ValueError(f'Online actual NAVSIM commands disagree for {method}: {errors}')
        result[method]={'max_errors_m_or_rad':errors.tolist(),'policy':claim}
    write(NAV/'online-bridge.json',{'actual_targets':selected,'observations':coordinates.plan_sha,
          'forecasts':bind(NAV/'exports.json'),'results':result})


def score_nav(protocol):
    import official
    official.ROOT=OUT
    official.score('TEST',protocol)


def stats_nav():
    from point_external_pairs import scene_scores
    a=read(NAV/'exports.json')
    rows={}
    v2_path=NAV/'native-v2'
    reference=scene_scores(v2_path,read(v2_path/'complete.json'),BASE).sort_index()
    groups=reference.log_name.str.rsplit('_',n=2).str[0]
    for proto in ('v1','v2'):
        native=NAV/f'native-{proto}'
        p=read(native/'complete.json')
        verified=read(NAV/f'{proto}-verified.json')
        if verified['native_sha256']!=digest(native/'complete.json') or verified['export_sha256']!=digest(NAV/'exports.json'):
            raise ValueError('Incomplete official NAVSIM identity binding')
        native_rows={m:scene_scores(native,p,m).sort_index() for m in a['files']}
        official={m:p['models'][m]['value'] for m in a['files']}
        original=native_rows[BASE]
        if not original.index.equals(reference.index):
            raise ValueError('V1 and V2 native token populations differ')
        _,ids,count=np.unique(groups,return_inverse=True,return_counts=True)
        n=len(count)
        boot=np.random.default_rng(271106).multinomial(n,np.full(n,1/n),size=10000)
        compared={}
        for arm,ref in ((MODES['teacher'],MODES['recorded']),(MODES['teacher'],BASE),(MODES['recorded'],BASE)):
            left,right=native_rows[arm],native_rows[ref]
            if not left.index.equals(right.index) or not left.index.equals(original.index):
                raise ValueError('Wrong NAVTEST recording-matched sample')
            delta=100*(left['score']-right['score']).to_numpy()
            draws=(boot@np.bincount(ids,weights=delta))/(boot@count)
            metrics={}
            for name in ('drivable_area_compliance','ego_progress','no_at_fault_collisions'):
                m1,m2=(p['models'][key] for key in (arm,ref))
                if m1['metric_counts'].get(name)==m2['metric_counts'].get(name)==len(left):
                    metrics[name]=m1['metric_values'][name]-m2['metric_values'][name]
            a1=read(NAV/f'{arm}.json')
            b1=read(NAV/f'{ref}.json')
            shift=np.linalg.norm((np.asarray([a1[k] for k in left.index])-np.asarray([b1[k] for k in left.index]))[...,:2],axis=-1).max(1)
            compared[f'{arm} minus {ref}']={'difference':float(delta.mean()),
                'ci95':np.quantile(draws,[.025,.975]).tolist(),'native_submetrics_delta_pp':metrics,
                'changed_commands_over_5cm':int((shift>.05).sum()),'maximum_point_shift_m':float(shift.max())}
        rows[proto]={'native_totals':official,'native':bind(native/'complete.json'),'pairwise':compared,
                     'scenes':len(original),'recordings':n}
    gate={k:{'A_v1':bool(rows['v1']['native_totals'][k]>=94),'B_v2':bool(rows['v2']['native_totals'][k]>=92)}
          for k in MODES.values()}
    write(NAV/'complete.json',{'protocols':rows,'eligible':gate,'frozen':bind(FROZEN),'genuine_command_exports':bind(NAV/'exports.json')})
    print({k:v['native_totals'] for k,v in rows.items()},gate,flush=True)


def score_waymo():
    import extension_heads as native
    from common import FREEZE,RUNTIME,bind as external_bind,once,sha
    from score_validation import combine,paired_intervals
    freeze()
    lock=read(FROZEN)
    out=OUT/'WOD'
    out.mkdir(exist_ok=True)
    native.ROOT=out
    formal=WOD_SOURCE/'dlc/features-complete.json'
    manifest=read(formal)
    parity=read(formal.with_name('independent-parity.json'))
    if (manifest['status']!='FEATURE_REPLAY_BITWISE_ACCEPTED' or parity['status']!='WOD_REPLAY_COMPLETE_BINARY_PARITY'
            or manifest['freeze_sha256']!=sha(FREEZE) or parity['manifest_sha256']!=sha(formal)
            or len(manifest['frames'])!=479 or set(manifest['frames'])!=set(read(FREEZE)['targets'])):
        raise ValueError('The exact original causal Waymo input comparison must cover all 479 scenes')
    baseline_folder=WOD_SOURCE/'heads/anchor-bc-mean-joint-a33/dlc'
    previous=read(baseline_folder/'accepted.json')
    old=previous['predictions']
    verify(Path(old['path']),old['sha256'])
    trajectory=read(old['path'])['trajectories']
    verify(Path(previous['row_scores']['path']),previous['row_scores']['sha256'])
    baseline=read(Path(previous['row_scores']['path']))['rfs']
    original=Actor(BC/'policy.json')
    models={k:Actor(TASK/value['path']) for k,value in lock['identities'].items()}
    values={k:{} for k in models}
    worst=0.
    torch.set_num_threads(6)
    with torch.inference_mode():
        for key,item in manifest['frames'].items():
            row=item['feature']
            verify(Path(row['path']),row['sha256'])
            with np.load(row['path'],allow_pickle=False) as data:
                z,q=(torch.from_numpy(data[k]).view(torch.bfloat16)[None] for k in ('z','query'))
                aux=torch.from_numpy(data['aux'])[None]
            worst=max(worst,float(np.max(np.abs(original(z,q,aux).numpy()[0]-np.asarray(trajectory[key])))))
            for mode,model in models.items():
                plan=model(z,q,aux)
                if plan.shape!=(1,8,3) or not torch.isfinite(plan).all():
                    raise ValueError(f'Wrong actual Waymo action for {mode}/{key}')
                values[mode][key]=plan[0].float().tolist()
    if worst>.00007:
        raise ValueError('Original BC online inference no longer reproduces certified Waymo forecasts')
    official={}
    for arm,forecasts in values.items():
        mode=lock['identities'][arm]
        native.freeze(arm,TASK/mode['path'],ACTOR,FROZEN,mode['sha256'])
        base=out/'heads'/arm
        once(base/'dlc/predicted.json',{'arm':arm,'freeze':external_bind(base/'freeze.json'),
             'paired_feature_manifest':external_bind(formal),'trajectories':forecasts})
        native.score(arm,'dlc')
        official[arm]=base/'dlc/accepted.json'
    values={arm:read(path.with_name('row-scores.json'))['rfs'] for arm,path in official.items()}
    values[BASE]=baseline
    labels=read(RUNTIME/'labels.json')
    frozen=read(FREEZE)
    results={}
    for cohort in ('paired','complete_history_only'):
        chosen=[k for k in frozen['targets'] if cohort=='paired' or k not in frozen['padding_targets']]
        strata={}
        for key in chosen:
            strata.setdefault(labels[key]['category'],[]).append(key)
        contrasts={}
        for left,right in ((MODES['teacher'],MODES['recorded']),(MODES['teacher'],BASE),(MODES['recorded'],BASE)):
            r=paired_intervals({'native-soft-mix':values[left],'original':values[right]},strata,True)['original']
            contrasts[f'{left} minus {right}']={'delta':r['main_minus_comparator'],'ci95':r['ci95']}
        results[cohort]={'frames':len(chosen),'official_RFS':{k:combine(v,strata)['rfs_overall'] for k,v in values.items()},
                         'paired':contrasts}
    write(out/'complete.json',{'causal_input':bind(formal),'same_policy':bind(FROZEN),
          'original_actor_waypoints_max_abs_m_or_rad':worst,'official':{k:bind(p) for k,p in official.items()},
          'results':results})
    print(results,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('export','bridge','v1','v2','stats','waymo'))
    cmd=cli.parse_args().action
    if cmd in ('v1','v2'):
        score_nav(cmd)
    else:
        {'export':export_nav,'bridge':bridge,'stats':stats_nav,'waymo':score_waymo}[cmd]()
