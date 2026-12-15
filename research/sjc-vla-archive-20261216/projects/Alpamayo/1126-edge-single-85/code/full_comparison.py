"""Pair frozen full NAVTEST outputs to both first-batch and stitched-camera baselines."""
import numpy as np
import pandas as pd
from checkpoint import TASK, digest, read, save, checked

NAME = 'v008-original-residual'
BASE = TASK.parent / '1126-navsim-adaptation/work'
OUT = TASK / 'records' / NAME / 'fulltest'

def summarize(g):
    delta = 100 * (g.calibrated - g.wide)
    sessions = g.log.str.rsplit('_', n=2).str[0]
    c = delta.groupby(sessions).agg(['sum','count'])
    index = np.random.default_rng(20261126).integers(0,len(c),(10000,len(c)))
    samples = c['sum'].to_numpy()[index].sum(1) / c['count'].to_numpy()[index].sum(1)
    return dict(tokens=g.token.nunique(),logs=g.log.nunique(),sessions=len(c),
                original=float(100*g.original.mean()),wide=float(100*g.wide.mean()),
                calibrated=float(100*g.calibrated.mean()),delta_vs_wide=float(delta.mean()),
                ci_vs_wide=np.quantile(samples,[.025,.975]).tolist(),
                dac_pct=float(100*g.drivable_area_compliance.mean()),
                collision_free_pct=float(100*g.no_at_fault_collisions.mean()),
                progress=float(100*g.ego_progress.mean()),ttc=float(100*g.time_to_collision_within_bound.mean()))

def main():
    obs=pd.read_csv(BASE/'observations.csv',dtype={'token':str})[['token','log','cmd']]
    assert len(obs)==12146 and obs.token.is_unique
    receipt=dict(archive_sha256=digest(checked(NAME)/'CHECKPOINT.json'),selection_sha256=digest(OUT/'FREEZE.json'), metrics={})
    for version in (1,2):
        raw=OUT/f'v{version}-paired.csv'
        wide=BASE/f'full/v{version}-paired.csv'
        trial=pd.read_csv(raw,dtype={'token':str}).rename(columns={'new':'calibrated','old':'raw_control'})
        ref=pd.read_csv(wide,dtype={'token':str}).rename(columns={'new':'wide','old':'original'})
        rows=trial.merge(ref[['token','seed','log','wide','original']],on=['token','seed','log'],validate='one_to_one')
        rows=rows.merge(obs,on=['token','log'],validate='many_to_one')
        assert len(rows)==len(trial)==len(ref)==12146*3 and np.allclose(rows.raw_control,rows.original,atol=1e-12,rtol=0)
        assert set(rows.seed)=={20261121,20261122,20261123} and (rows.groupby('seed').token.nunique()==12146).all()
        per_seed={int(seed):summarize(g) for seed,g in rows.groupby('seed')}
        by_command={int(cmd):summarize(g) for cmd,g in rows.groupby('cmd')}
        all_rows=summarize(rows)
        assert abs(all_rows['calibrated']-read(OUT/f'v{version}.json')['score'])<1e-8
        receipt['metrics'][str(version)]=dict(overall=all_rows,by_command=by_command,by_seed=per_seed,
              source_sha256=digest(raw),wide_sha256=digest(wide))
    receipt['both_scores_above_85']=all(row['overall']['calibrated']>85 for row in receipt['metrics'].values())
    save(OUT/'comparison.json',receipt)
if __name__=='__main__':
    main()
