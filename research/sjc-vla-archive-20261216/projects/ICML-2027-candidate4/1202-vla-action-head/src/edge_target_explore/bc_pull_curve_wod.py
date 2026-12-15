"""Complete native requested Waymo arms using their exact already verified online identities."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

from readout import TASK


ROOT=TASK/'runtime/edge-target-explore/bc-pull-curve'
SOURCE=TASK/'runtime/edge-target-explore/bc-less-pull'
BASE='anchor-bc-mean-joint-a33'
PURE='anchor-bc-mean-pure-control'
ARMS={'anchor-bc-mean-hard-control':'anchor-bc-mean-hard-control','bc-mean-joint-a16':'anchor-bc-mean-joint-a16'}


def replay():
    import numpy as np
    import torch

    from anchor_explore import PACKAGE, digest, read, unchanged
    from bc_expand import bind
    from hug_panel import HOME
    from hug_readout import module

    proof=ROOT/'signed-identity.json'
    targets={}
    for name,arm in ARMS.items():
        binding=SOURCE/'HUG-identities'/(name+'.json')
        cfg=read(HOME/arm/'hug-entry.json')
        score=read(binding)
        program,weights=Path(cfg['plugin']),Path(cfg['weights'])
        if (score['checkpoint']!=digest(weights) or score['actor']!=digest(program)
                or score['checkpoint']!=cfg['weights_sha256'] or score['actor']!=cfg['plugin_sha256']):
            raise ValueError('Waymo replay cannot change the same physical actor and NAVTEST identity')
        targets[arm]={'actor':bind(program),'policy':bind(weights),'authoritative_NAV_and_HUG_bridge':bind(binding)}
    pure=read(HOME/PURE/'hug-entry.json')
    baseline=read(HOME/BASE/'hug-entry.json')
    weights=(Path(pure['weights']),Path(baseline['weights']))
    cfg,old=map(read,weights)
    if (cfg['reference_weights']!=old['reference_weights'] or cfg['programs']!=old['programs']
            or cfg['mode']!='pure' or cfg['rule']['alpha']!=1.):
        raise ValueError('The alpha=1 member must represent the identical three direct reference students')
    # Compare the actual pure deployment with the same candidate/BC actor at alpha=1.
    alternate=ROOT/'alpha-one-proof-policy.json'
    unchanged(alternate,{**old,'rule':{**old['rule'],'alpha':1.}})
    torch.set_num_threads(1)
    with np.load(PACKAGE/'example-features.npz',allow_pickle=False) as raw:
        observations=tuple(torch.from_numpy(raw[k]) for k in ('z','query','aux'))
    a=module('bc_pure_equivalence',Path(pure['plugin'])).load_policy(weights[0])(*observations)
    b=module('bc_curve_alpha_one',Path(baseline['plugin'])).load_policy(alternate)(*observations)
    if not torch.equal(a,b):
        raise ValueError('Pure reference and fixed alpha=1 do not reproduce real features bitwise')
    unchanged(proof,{'lower_arms':targets,'pure_identity':{'pure':bind(weights[0]),'alpha_one':bind(alternate),
                                                          'same_real_observations_bitwise':len(a)}})
    shell=['bash',str(TASK/'src/edge_waymo/run_extension.sh')]
    def score(arm):
        row=targets[arm]
        options=['--weights',str(TASK/row['policy']['path']),'--program',str(TASK/row['actor']['path']),
                 '--proof',str(proof),'--weight-sha',row['policy']['sha256']]
        for stage,opts in [('freeze',options),('infer',[]),('score',[])]:
            subprocess.run([*shell,stage,arm,*opts],cwd=TASK,check=True)
    with ThreadPoolExecutor(2) as workers:
        list(workers.map(score,ARMS.values()))


def accepted():
    from waymo_ab import FREEZE, HEADS, OUT, RUNTIME, bind, extension, once, paired_intervals, read
    proof=ROOT/'signed-identity.json'
    release=read(proof)
    features=OUT/'extensions/dlc/features-complete.json'
    original=OUT/'dlc/accepted.json'
    frames=read(FREEZE)
    evidence=read(features)
    if set(evidence['frames'])!=set(frames['targets']) or len(frames['targets'])!=479 or evidence['status']!='FEATURE_REPLAY_BITWISE_ACCEPTED':
        raise ValueError('Need the verified same causal Waymo rated-frame population')
    data={}
    for arm in (*ARMS.values(),BASE,PURE):
        folder=HEADS/arm/'dlc'
        proof_of_arm=folder.parent/'freeze.json'
        w,rows=extension(folder,arm,original,features)
        if arm in ARMS.values():
            locked=read(proof_of_arm)
            if (locked['proof']!=bind(proof) or locked['weights']['sha256']!=release['lower_arms'][arm]['policy']['sha256']
                    or locked['program']['sha256']!=release['lower_arms'][arm]['actor']['sha256']):
                raise ValueError('The native WOD and HUG/NAV actor signatures do not match')
        if set(rows)!=set(frames['targets']):
            raise ValueError('Trajectory scores do not align the exact original Waymo rating observations')
        data[arm]=(w['results'],rows,bind(folder/'accepted.json'))
    labels=read(RUNTIME/'labels.json')
    matched={}
    for section in ('paired','complete_history_only'):
        keys=[k for k in frames['targets'] if section=='paired' or k not in frames['padding_targets']]
        categories={}
        for k in keys:
            categories.setdefault(labels[k]['category'],[]).append(k)
        if len(categories)!=10 or len(keys)!=(479 if section=='paired' else 478):
            raise ValueError('Changed Waymo rating coverage')
        arms={}
        for arm in ARMS.values():
            rows=data[arm][1]
            effects={}
            for other in (BASE,PURE):
                paired=paired_intervals({'native-soft-mix':rows,'original':data[other][1]},categories,True)['original']
                effects[other]={'difference':paired['main_minus_comparator'],'ci95':paired['ci95']}
            arms[arm]=effects
        matched[section]={'rated_frames':len(keys),'spotlight':None,'RFS':{k:v[0][section]['rfs_overall'] for k,v in data.items()},
                          'differences':arms}
    result={'identity':bind(proof),'same_16_card_WOD_features':bind(features),'matched':matched,
            'native':{k:v[2] for k,v in data.items()},'scope':'fixed Waymo project 4s/5s scoring; no policy chosen on Waymo'}
    once(ROOT/'WOD/accepted.json',result)
    print(matched['paired'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('replay','accepted'))
    a=cli.parse_args()
    {'replay':replay,'accepted':accepted}[a.stage]()
