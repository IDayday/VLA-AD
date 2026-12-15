"""Verify fixed retraining seeds and pair each arithmetic mean by native recording."""

import argparse

import numpy as np

from native_label_scale import ANCHOR, MODELS, LABEL, SIZE, RUN, SEED, TASK, STEPS, BATCH, bind, digest, read, unchanged, per_scene


PLAN = TASK/'research/edge-native-label-scale-three-seeds.md'
REPEATS = (271599,271600)
SEEDS = (SEED,*REPEATS)
OUTPUT = RUN/'three-seeds'


def lock():
    first = RUN/'official'/str(SEED)
    study={'plan':bind(PLAN),'shared_source':bind(RUN/'source-frozen.json'),
           'program':bind(TASK/'src/edge_target_explore/native_label_scale.py'),
           'previous_first_seed':{k:bind(first/(k+'-accepted.json')) for k in ('v1','v2')},
           'extra_seeds':list(REPEATS),'all_seeds':list(SEEDS),'updates':STEPS,'batch':BATCH,
           'scope':'training-seed robustness registered after first-seed results'}
    unchanged(OUTPUT/'freeze.json',study)


def aggregate():
    lock()
    roster = ANCHOR/'NAVTEST/v2'
    reference = per_scene(roster,read(roster/'complete.json'),'bc-mean-joint-a33')
    groups,membership,counts=np.unique(reference.log_name.str.rsplit('_',n=2).str[0],return_inverse=True,return_counts=True)
    if len(groups)!=44 or len(reference)!=12146:
        raise ValueError('Expected all 44 original scenario recording groups')
    bootstrap=np.random.default_rng(271601).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=10000)
    by_seed={}
    values={k:{name:[] for name in MODELS} for k in ('v1','v2_with_EC','v2_without_EC')}
    layer={'v1':('v1','score'),'v2_with_EC':('v2','score'),'v2_without_EC':('v2','pdm_score')}
    for seed in SEEDS:
        home=RUN/'official'/str(seed)
        states={p:read(home/p/'complete.json') for p in ('v1','v2')}
        official={p:read(home/(p+'-accepted.json')) for p in ('v1','v2')}
        if any(official[p]['native']!=bind(home/p/'complete.json') or official[p]['official_scenes']!=12146
               for p in ('v1','v2')):
            raise ValueError('A repeated factorial result lacks its complete native acceptance')
        signed={name:read(RUN/'trained'/str(seed)/name/'complete.json') for name in MODELS}
        for arm in MODELS:
            direct=home/(arm+'.json')
            if any(states[p]['predictions'][arm]['sha256']!=digest(direct) for p in ('v1','v2')):
                raise ValueError('A repeated student or teacher arm uses different physical trajectories across protocols')
            if signed[arm]['seed']!=seed or signed[arm]['updates']!=STEPS or signed[arm]['exposures']!=STEPS*BATCH:
                raise ValueError('The multiple training seeds do not share the same fit budget')
        for metric,(version,column) in layer.items():
            for name in MODELS:
                rows=per_scene(home/version,states[version],name)
                if not rows.index.equals(reference.index):
                    raise ValueError('A native observation differs between the repeated arms')
                values[metric][name].append(100*rows[column].to_numpy())
        by_seed[str(seed)]={'native':{v:bind(home/v/'complete.json') for v in ('v1','v2')},
                            'scored':{v:bind(home/(v+'-accepted.json')) for v in ('v1','v2')},
                            'sources':bind(RUN/'trained'/str(seed)/'complete.json'),
                            'predictions':{name:bind(home/(name+'.json')) for name in MODELS}}
    summary={}
    for metric,cells in values.items():
        x={name:np.stack(rows,axis=0) for name,rows in cells.items()}
        s={str(n):x[f'student-{n}']-x[f'teacher-{n}'] for n in SIZE}
        contrasts={'student_minus_teacher_at_5120':s['5120'],'student_minus_teacher_at_72075':s['72075'],
                   'alignment_by_scale_interaction':s['72075']-s['5120'],
                   **{f'{key}_72075_minus_5120':x[f'{key}-72075']-x[f'{key}-5120'] for key in LABEL}}
        paired={}
        for name,array in contrasts.items():
            average=array.mean(0)
            boots=(bootstrap@np.bincount(membership,weights=average, minlength=len(groups)))/(bootstrap@counts)
            paired[name]={'by_seed':dict(zip(map(str,SEEDS),array.mean(1).tolist(),strict=True)),
                          'mean_over_three_seeds':float(average.mean()),'recording_ci95':np.quantile(boots,[.025,.975]).tolist(),
                          'min_seed_effect':float(array.mean(1).min()),'max_seed_effect':float(array.mean(1).max())}
        summary[metric]={'cells_by_seed':{name:dict(zip(map(str,SEEDS),rows.mean(1).tolist(),strict=True)) for name,rows in x.items()},
                         'cell_three_seed_means':{name:float(rows.mean()) for name,rows in x.items()},'paired':paired}
    unchanged(OUTPUT/'accepted.json',{'source':bind(OUTPUT/'freeze.json'),'seeds':by_seed,'scenes':len(reference),
             'recordings':len(groups),'metric_pairs':summary,'interval':'cluster bootstrap of seed-averaged same-scene effects'})
    print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('lock','aggregate'))
    {'lock':lock,'aggregate':aggregate}[p.parse_args().action]()
