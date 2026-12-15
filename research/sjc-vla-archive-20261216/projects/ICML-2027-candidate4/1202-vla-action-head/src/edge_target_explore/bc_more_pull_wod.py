"""Score fixed larger pulls on the existing exact Waymo replay and named controls."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

from readout import TASK


ROOT=TASK/'runtime/edge-target-explore/bc-more-pull'
ARMS=('bc-mean-joint-a50','bc-mean-joint-a67')
BASE='anchor-bc-mean-joint-a33'
PURE='anchor-bc-mean-pure-control'


def replay():
    from bc_more_pull import ACTOR, model
    from bc_expand import bind
    from anchor_explore import read, unchanged

    proof=ROOT/'causal-identity.json'
    base=read(ROOT/'frozen.json')
    policies={n:bind(model(n)[1]) for n in ARMS}
    unchanged(proof,{'frozen':bind(ROOT/'frozen.json'),'rule':base['rules'],'policies':policies,
                    'program':bind(ACTOR),'same_NAVTEST_forecasts':bind(ROOT/'NAVTEST/exports.json')})
    shell=['bash',str(TASK/'src/edge_waymo/run_extension.sh')]
    def run(name):
        policy=policies[name]
        arm='anchor-'+name
        for stage,opts in (('freeze',['--weights',str(TASK/policy['path']),'--program',str(ACTOR),
                                     '--proof',str(proof),'--weight-sha',policy['sha256']]),('infer',[]),('score',[])):
            subprocess.run([*shell,stage,arm,*opts],check=True,cwd=TASK)
    with ThreadPoolExecutor(2) as workers:
        list(workers.map(run,ARMS))


def pair():
    from waymo_ab import FREEZE, HEADS, OUT, RUNTIME, bind, extension, once, paired_intervals, read, sha

    features=OUT/'extensions/dlc/features-complete.json'
    root=OUT/'dlc/accepted.json'
    locked=read(FREEZE)
    f=read(features)
    if f['status']!='FEATURE_REPLAY_BITWISE_ACCEPTED' or set(f['frames'])!=set(locked['targets']) or len(locked['targets'])!=479:
        raise ValueError('The same frozen 16-card causal features are required for each real rated frame')
    proof=ROOT/'causal-identity.json'
    p=read(proof)
    if any(sha(TASK/v['path'])!=v['sha256'] for v in p['policies'].values()):
        raise ValueError('Changed fixed Waymo actor configuration')
    inputs={}
    for name in ('anchor-'+n for n in ARMS):
        d=HEADS/name
        native=read(d/'freeze.json')
        if native['proof']!=bind(proof) or native['weights']['sha256']!=p['policies'][name[7:]]['sha256']:
            raise ValueError('Waymo result must bind the same actual NAVTEST actor')
    for name in (*('anchor-'+n for n in ARMS),BASE,PURE):
        d=HEADS/name/'dlc'
        score,by_vote=extension(d,name,root,features)
        inputs[name]={'result':score['results'],'vote':by_vote,'receipt':bind(d/'accepted.json')}
    original=read(root)
    rows=read(OUT/'dlc/row-scores.json')['rfs']
    for name in ('expert','expert-native-5s'):
        inputs[name]={'result':{k:v['arms'][name] for k,v in original['results'].items() if 'arms' in v},
                      'vote':rows[name],'receipt':bind(root)}
    labels=read(RUNTIME/'labels.json')
    scopes={}
    for scope in ('paired','complete_history_only'):
        token=[v for v in locked['targets'] if scope=='paired' or v not in locked['padding_targets']]
        if len(token)!=(479 if scope=='paired' else 478):
            raise ValueError('Wrong exact paired native rated Waymo scenes')
        groups={}
        for key in token:
            groups.setdefault(labels[key]['category'],[]).append(key)
        if any(set(v['vote'])!=set(locked['targets']) for v in inputs.values()) or len(groups)!=10:
            raise ValueError('Different native RFS score rows')
        values={k:v['result'][scope]['rfs_overall'] for k,v in inputs.items()}
        deltas={}
        for name in ('anchor-'+n for n in ARMS):
            deltas[name]={}
            for ref in (BASE,PURE,'expert','expert-native-5s'):
                x=paired_intervals({'native-soft-mix':inputs[name]['vote'],'original':inputs[ref]['vote']},groups,True)['original']
                deltas[name][ref]={'difference':x['main_minus_comparator'],'ci95':x['ci95']}
        scopes[scope]={'rated_frames':len(token),'RFS':values,'Spotlight':None,'paired':deltas}
    result={'scopes':scopes,'causal':bind(proof),'feature_manifest':bind(features),'native':{k:v['receipt'] for k,v in inputs.items()},
            'evaluation_scope':'same native Waymo RFS scorer, fixed project 4s/5s completion. No Waymo selection.'}
    once(ROOT/'WOD/accepted.json',result)
    print({k:v['RFS'] for k,v in scopes.items()},flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('replay','pair'))
    a=cli.parse_args()
    {'replay':replay,'pair':pair}[a.phase]()
