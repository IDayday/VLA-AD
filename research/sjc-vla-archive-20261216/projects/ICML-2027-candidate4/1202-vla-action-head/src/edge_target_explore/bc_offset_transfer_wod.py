"""Score the exact clean/offset rollout actors on the already accepted Waymo frames."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess

from readout import TASK


STUDY=TASK/'runtime/edge-target-explore/bc-paired-offset/transfer'
ARMS=('bc-paired-clean-a33','bc-paired-offset-a33')
BASE='anchor-bc-mean-joint-a33'


def replay():
    from bc_offset_transfer import ACTOR,model,verify
    from anchor_explore import read
    from bc_expand import bind

    verify()
    proof=STUDY/'frozen.json'
    signed=read(proof)
    shell=['bash',str(TASK/'src/edge_waymo/run_extension.sh')]
    def record(arm):
        _,cfg=model(arm)
        actor_proof=STUDY/'hug-proofs'/(arm+'.json')
        ident=read(actor_proof)
        if signed['actors'][arm]!=bind(actor_proof) or ident['policy']!=bind(cfg):
            raise ValueError('Official Waymo must use the identical frozen tested NAV/HUG actor')
        freeze=['--weights',str(cfg),'--program',str(ACTOR),'--proof',str(actor_proof),'--weight-sha',ident['checkpoint']]
        for stage,opts in (('freeze',freeze),('infer',[]),('score',[])):
            subprocess.run([*shell,stage,arm,*opts],cwd=TASK,check=True)
    with ThreadPoolExecutor(2) as work:
        list(work.map(record,ARMS))


def pair():
    from waymo_ab import FREEZE,HEADS,OUT,RUNTIME,bind,extension,once,paired_intervals,read

    features=OUT/'extensions/dlc/features-complete.json'
    original=OUT/'dlc/accepted.json'
    signed=read(FREEZE)
    if len(signed['targets'])!=479 or set(read(features)['frames'])!=set(signed['targets']):
        raise ValueError('Changed original 16-card causal rated Waymo features')
    names={k:extension(HEADS/k/'dlc',k,original,features) for k in (*ARMS,BASE)}
    model=original.parent/'row-scores.json'
    official=read(original)
    for n in ('expert','expert-native-5s'):
        names[n]=({'results':{k:v['arms'][n] for k,v in official['results'].items() if 'arms' in v}},
                  read(model)['rfs'][n])
    for k in ARMS:
        cfg=read(HEADS/k/'freeze.json')
        actor_proof=STUDY/'hug-proofs'/(k+'.json')
        witness=read(actor_proof)
        if cfg['weights']['sha256']!=witness['checkpoint'] or cfg['proof']!=bind(actor_proof):
            raise ValueError('Exact cross-dataset learner identity failed')
    cases=read(RUNTIME/'labels.json')
    effect={}
    for scope in ('paired','complete_history_only'):
        all_tokens=[t for t in signed['targets'] if scope=='paired' or t not in signed['padding_targets']]
        groups={}
        for f in all_tokens:
            groups.setdefault(cases[f]['category'],[]).append(f)
        if (len(all_tokens)!=(479 if scope=='paired' else 478) or len(groups)!=10
                or any(set(v[1])!=set(signed['targets']) for v in names.values())):
            raise ValueError('Waymo RFS population changed')
        sides=[(ARMS[1],ARMS[0]),*((k,b) for k in ARMS for b in (BASE,'expert','expert-native-5s'))]
        effects={}
        for a,b in sides:
            d=paired_intervals({'native-soft-mix':names[a][1],'original':names[b][1]},groups,True)['original']
            effects[f'{a} minus {b}']={'rfs_delta':d['main_minus_comparator'],'ci95':d['ci95']}
        effect[scope]={'rated_frames':len(all_tokens),'RFS':{k:v[0]['results'][scope]['rfs_overall'] for k,v in names.items()},
                       'Spotlight':None,'differences':effects}
    once(STUDY/'waymo-accepted.json',{'same_actor':bind(STUDY/'frozen.json'),'features':bind(features),'scope':effect,
         'native':{k:bind(HEADS/k/'dlc/accepted.json') if not k.startswith('expert') else bind(original) for k in names},
         'timing':'project frozen four-second predictions, official five-second RFS scoring; G2 true 5 s included as a reference'})
    print(effect['paired'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('replay','pair'))
    args=cli.parse_args()
    {'replay':replay,'pair':pair}[args.stage]()
