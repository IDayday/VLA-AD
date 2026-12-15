"""Aggregate real native predictions, preserve missing rows and bound fixed-population scores."""
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
from checkpoint import TASK,read,save,digest
from native_cohorts import SEEDS
from persistent_launch import EXEC,WORK
from persistent_full import FINAL,CODE

def aggregate(v):
    root=WORK/FINAL;rc=read(root/'COMPUTED.json');ledger=read(root/'NATIVE-NO-OUTPUT.json')
    assert rc['status']=='accepted' and rc['seeds']==SEEDS and rc['scenes']==12146
    cases=read(EXEC/'full-score-locators.json');logs={c['token']:c['log_name'] for c in cases}
    sys.path.insert(0,str(CODE));from score import runtime;from contract import WORK as original_work
    runtime(v);os.environ['NAVSIM_EXP_ROOT']=str(root/f'scorer-cache-{v}')
    from aggregate import official_v2
    if v==2:from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping
    raw=pd.concat((pd.read_pickle(f) for f in sorted((root/f'scores-v{v}').glob('block-*.pkl'))),ignore_index=True)
    assert len(raw)==ledger['produced']==len(cases)*3-rc['native_missing'] and not raw.duplicated(['token','seed']).any()
    pieces=[];statistics={};bounds={};coverage={};orphan_by_seed={}
    for seed in SEEDS:
        miss={t for t,s in ledger['missing'].items() if seed in s}
        g=raw.loc[raw.seed==seed].copy();assert set(g.token)==set(logs)-miss
        ref=pd.read_csv(original_work/'summary'/f'v{v}/edge-single'/f'TEST-{seed}.csv',dtype={'token':str}).set_index('token')
        orphan=set()
        if v==2:
            complete_geometry=ref.reset_index()[['token','log_name','start_time']].copy()
            assert g.frame_type.nunique()==1
            complete_geometry['frame_type']=g.frame_type.iloc[0]
            all_pairs=infer_start_adjacent_mapping(complete_geometry)
            assert set(all_pairs)==set(ref.index[ref.two_frame_extended_comfort.notna()])
            usable={n:p for n,p in all_pairs.items() if n not in miss and p not in miss}
            assert infer_start_adjacent_mapping(g)==usable
            orphan={n for n,p in all_pairs.items() if n not in miss and p in miss}
            scored=official_v2(g)[0].set_index('token')
            assert set(scored.index[scored.two_frame_extended_comfort.notna()])==set(usable)
        else:scored=g.set_index('token')
        orphan_by_seed[seed]=sorted(orphan)
        cols=['score','no_at_fault_collisions','drivable_area_compliance','ego_progress','time_to_collision_within_bound']
        scored=scored[cols].reindex(list(logs))
        scored.index.name='token';scored['log']=pd.Series(logs);scored['seed']=seed;scored['legacy_original']=ref.score
        scored['valid_trajectory']=~scored.index.isin(miss);scored['missing_original_ec_predecessor']=scored.index.isin(orphan)
        assert set(scored.index[scored.score.isna()])==miss and scored.score.dropna().between(0,1).all()
        known=scored.loc[scored.valid_trajectory & ~scored.missing_original_ec_predecessor,'score'];unknown=len(logs)-len(known)
        bounds[seed]=[100*known.sum()/len(logs),100*(known.sum()+unknown)/len(logs)]
        statistics[seed]=float(scored.score.mean()*100)
        coverage[seed]=dict(requested=len(logs),valid=len(logs)-len(miss),no_output=sorted(miss),missing_ec_predecessor=sorted(orphan))
        pieces.append(scored.reset_index())
    out=pd.concat(pieces,ignore_index=True);dest=TASK/'records'/FINAL/'persistent-full';csv=dest/f'v{v}-paired.csv'
    tmp=csv.with_suffix('.tmp');out.to_csv(tmp,index=False);tmp.replace(csv)
    save(dest/f'v{v}.json',dict(status='accepted',name=FINAL,archive=rc['archive'],seeds=SEEDS,score=float(np.mean(list(statistics.values()))),
        by_seed=statistics,endpoints=12146,rows=len(out),valid_rows=len(raw),native_missing=rc['native_missing'],csv=digest(csv),
        mean_semantics='mean of each seed official score over produced trajectories; missing rows explicitly NaN',
        coverage=coverage,fixed_denominator_bounds_by_seed=bounds,fixed_denominator_bounds=np.mean(list(bounds.values()),axis=0).tolist()))
def accept():
    dest=TASK/'records'/FINAL/'persistent-full';root=WORK/FINAL;rc=read(root/'COMPUTED.json');raw=read(root/'NATIVE-NO-OUTPUT.json')
    agg={str(v):read(dest/f'v{v}.json') for v in (1,2)}
    for v,o in agg.items():
        assert o['archive']==rc['archive'] and o['rows']==36438 and o['valid_rows']==raw['produced'] and o['csv']==digest(dest/f'v{v}-paired.csv')
    save(dest/'ACCEPTED.json',dict(status='accepted',name=FINAL,stage='persistent-full',archive=rc['archive'],scores={v:o['score'] for v,o in agg.items()},
        by_seed={v:o['by_seed'] for v,o in agg.items()},seeds=SEEDS,endpoints=12146,logs=136,sessions=44,rows_per_protocol=36438,
        produced_trajectories=raw['produced'],native_missing=rc['native_missing'],full_trajectory_coverage=rc['native_missing']==0,
        score_definition='per-seed valid-trajectory mean; each seed equally weighted',
        fixed_denominator_bounds={v:o['fixed_denominator_bounds'] for v,o in agg.items()},coverage={v:o['coverage'] for v,o in agg.items()},
        physical_gpus=16,performance_receipt=digest(root/'COMPUTED.json'),manifest=digest(EXEC/'full-observation-locators.json')))
if __name__=='__main__':
    aggregate(int(sys.argv[1])) if sys.argv[1]!='accept' else accept()
