"""Measure the paired effect of the v016 training loss against its frozen v010 parent."""
from pathlib import Path
import numpy as np
import pandas as pd
from checkpoint import TASK, checked, digest, read, save

NAME = 'v016-visual-axles'
PARENT = 'v010-original-visual'
SEEDS = [20261121, 20261122, 20261123]
KEYS = ['token', 'seed', 'log']
COMPONENTS = ['no_at_fault_collisions', 'drivable_area_compliance', 'ego_progress', 'time_to_collision_within_bound']

def main():
    trial = TASK/'records'/NAME/'fulltest'
    reference = TASK/'records'/PARENT/'fulltest'
    assert read(checked(NAME)/'CHECKPOINT.json')['parent'] == PARENT
    assert digest(trial/'inputs/MANIFEST.json') == digest(reference/'inputs/MANIFEST.json')
    assert read(trial/'FREEZE.json')['parent_acceptance'] == digest(reference/'ACCEPTED.json')
    summary = {}
    for v in (1,2):
        filename = f'v{v}-paired.csv'
        arms = []
        for folder,name in [(reference,PARENT),(trial,NAME)]:
            receipt = read(folder/'ACCEPTED.json')
            assert receipt['status']=='accepted' and receipt['archive']==digest(checked(name)/'CHECKPOINT.json')
            assert receipt['metrics'][str(v)]['score_sha']==digest(folder/filename)
            arms.append(pd.read_csv(folder/filename,dtype={'token':str}))
        pair = arms[0].merge(arms[1],on=KEYS,validate='one_to_one',suffixes=('_parent','_trial'))
        assert len(pair)==len(arms[0])==len(arms[1])==12146*3 and pair.token.nunique()==12146
        assert sorted(pair.seed.unique())==SEEDS and pair.log.nunique()==136
        assert np.allclose(pair.old_parent,pair.old_trial,atol=1e-12,rtol=0)
        parent = 100*pair.new_parent
        child = 100*pair.new_trial
        delta = child-parent
        sessions = pair.log.str.rsplit('_',n=2).str[0]
        clusters = delta.groupby(sessions).agg(['sum','count'])
        assert len(clusters)==44
        draw = np.random.default_rng(26).integers(0,44,(10000,44))
        distribution = clusters['sum'].to_numpy()[draw].sum(1)/clusters['count'].to_numpy()[draw].sum(1)
        seeds = {}
        for seed in SEEDS:
            use = pair.seed==seed
            assert use.sum()==12146
            seeds[seed]=dict(parent=float(parent[use].mean()),trial=float(child[use].mean()),delta=float(delta[use].mean()))
        by_command = {}
        by_parent = read(reference/'comparison.json')['metrics'][str(v)]['by_command']
        by_trial = read(trial/'comparison.json')['metrics'][str(v)]['by_command']
        for command, group in by_parent.items():
            other=by_trial[command]
            assert group['tokens']==other['tokens']
            by_command[command]=dict(tokens=group['tokens'],parent=group['calibrated'],trial=other['calibrated'],
                                     delta=other['calibrated']-group['calibrated'])
        summary[v]=dict(parent=float(parent.mean()),trial=float(child.mean()),delta=float(delta.mean()),by_command=by_command,
            session_ci=np.quantile(distribution,[.025,.975]).tolist(),per_seed=seeds,
            components={k:dict(parent=float(100*pair[k+'_parent'].mean()),trial=float(100*pair[k+'_trial'].mean()),
                               delta=float(100*(pair[k+'_trial']-pair[k+'_parent']).mean())) for k in COMPONENTS},
            parent_csv=digest(reference/filename),trial_csv=digest(trial/filename))
    save(trial/'VS_V010.json',dict(status='accepted',parent=PARENT,trial=NAME,scenes=12146,logs=136,sessions=44,
        seeds=SEEDS,matched_rows_per_metric=36438,bootstrap_draws=10000,bootstrap_unit='collection session',metrics=summary))

if __name__=='__main__':
    main()
