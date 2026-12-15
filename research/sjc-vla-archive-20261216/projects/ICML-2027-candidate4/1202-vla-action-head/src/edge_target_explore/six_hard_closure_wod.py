"""Apply standard Waymo RFS scoring to the single filed six-hard mean."""

import argparse
import subprocess

from readout import TASK


ROOT=TASK/'runtime/edge-target-explore/six-hard-closure'
HARD='six-hard-mean'
ANCHOR='proposal-ensemble-se2-mean'
EXTERNAL=TASK/'runtime/edge-external/proposal-ensemble/WOD'


def replay():
    from six_hard_closure import ACTOR, CONFIG, LOCK
    from anchor_explore import read
    from bc_expand import bind

    proof=ROOT/'hug-proofs'/(HARD+'.json')
    if read(proof)['authority']!=bind(LOCK):
        raise ValueError('The same one-change causal hard actor must drive Waymo')
    basis=['bash',str(TASK/'src/edge_waymo/run_extension.sh')]
    for stage,extra in (('freeze',['--weights',str(CONFIG),'--program',str(ACTOR),'--proof',str(proof),
                                  '--weight-sha',read(proof)['checkpoint']]),('infer',[]),('score',[])):
        subprocess.run([*basis,stage,HARD,*extra],cwd=TASK,check=True)


def pair():
    from waymo_ab import FREEZE, HEADS, OUT, RUNTIME, bind, extension, once, paired_intervals, read

    manifest=OUT/'extensions/dlc/features-complete.json'
    common=OUT/'dlc/accepted.json'
    models={HARD:HEADS/HARD/'dlc',ANCHOR:EXTERNAL/'heads'/ANCHOR/'dlc'}
    actual={name:extension(path,name,common,manifest) for name,path in models.items()}
    freeze=read(FREEZE)
    category=read(RUNTIME/'labels.json')
    if (len(freeze['targets'])!=479 or read(manifest)['cards']!=16 or
        any(set(v[1])!=set(freeze['targets']) for v in actual.values())):
        raise ValueError('Expected the actual official common rated population')
    outcomes={}
    for split,target in (('paired',479),('complete_history_only',478)):
        groups={}
        for k in freeze['targets']:
            if split=='paired' or k not in freeze['padding_targets']:
                groups.setdefault(category[k]['category'],[]).append(k)
        if sum(map(len,groups.values()))!=target:
            raise ValueError('Different true rated category cohort')
        measurements={n:d[0]['results'][split] for n,d in actual.items()}
        observed=paired_intervals({'native-soft-mix':actual[ANCHOR][1],'original':actual[HARD][1]},groups,True)['original']
        outcomes[split]={'RFS':{k:v['rfs_overall'] for k,v in measurements.items()},'B_minus_hard':observed['main_minus_comparator'],
                         'ci95':observed['ci95'],'Spotlight':None,'frames':target}
    once(ROOT/'waymo-accepted.json',{'scores':outcomes,'features':bind(manifest),'scheme':'native 4-to-5-second shared tail',
          'native':{k:bind(v/'accepted.json') for k,v in models.items()}})
    print(outcomes,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('replay','pair'))
    {'replay':replay,'pair':pair}[parser.parse_args().phase]()
