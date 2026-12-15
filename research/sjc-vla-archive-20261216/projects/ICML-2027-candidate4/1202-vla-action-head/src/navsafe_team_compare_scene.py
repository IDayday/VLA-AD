"""Compare one newly reproduced native IL episode to the matching team's untouched S0 artifact."""
import argparse
import json
from pathlib import Path

import numpy as np

from navsafe_team_run_scene import atomic, sha

TASK=Path(__file__).resolve().parents[1]
ROOT=TASK/'runtime/navsafe_senior_ppu'
TEAM=Path('/mnt/zhangt_workspace/project/1127-navsafe-repair-evaluation')


def read(path):
    return json.loads(path.read_bytes())


def compare(dir_source,dir_check):
    name='plan_records.json'
    a,b=(read(d/name) for d in (dir_source,dir_check))
    da,db=({r['frame']:r for r in x['predictions'] if not r.get('is_warmup',False)} for x in (a,b))
    both=sorted(set(da)&set(db))
    fields=('selected_ego','selected_world','ego_position','ego_heading')
    diffs={k: [] for k in fields}
    for i in both:
        for key in diffs:
            orig=np.asarray(da[i][key],dtype=float)
            ours=np.asarray(db[i][key],dtype=float)
            if orig.shape!=ours.shape:
                raise ValueError('Mismatched plan shape at an aligned frame')
            diffs[key].append(float(np.max(np.abs(orig-ours))))
    oid='navsafe_metrics.json'
    ma,mb=(read(d/oid) for d in (dir_source,dir_check))
    statuses=read(dir_check/'attempt_status.json')
    if ma['status']!='scored' or mb['status']!='scored' or statuses['state']!='PASS_SCORED_EXPERIMENTAL_PPU':
        raise ValueError('Comparison requires actual completed native score receipts')
    ih=dir_check/'policy_inputs.jsonl'
    trace=[json.loads(s) for s in ih.read_text().splitlines()]
    if not trace or len({(z['frame'],z['seed']) for z in trace})!=len(trace) or {z['seed'] for z in trace}!={0}:
        raise ValueError('Missing or inconsistent native S0 input hashes')
    block={k: {'historical':ma[k],'replay':mb[k]} for k in ('frames','termination','metrics')}
    e=diffs['selected_ego']
    return {'status':'S0_HISTORICAL_IL_EXPERIMENTAL_PPU_REPLAYED',
            'historical_path':str(dir_source),'new_path':str(dir_check),
            'simulator_seed':0,'scope':'experimental PPU renderer with native Driving Score implementation',
            **block,'score_absolute_difference':abs(ma['metrics']['driving_score']-mb['metrics']['driving_score']),
            'scored_plan_counts':(len(da),len(db)),'same_scored_plan_frames':set(da)==set(db),
            'aligned_plans':len(both),'aligned_plan_frames':both,
            'max_abs_replay_difference':{k:max(v) if v else None for k,v in diffs.items()},
            'scored_plan_exactly_equal':set(da)==set(db) and bool(e) and max(e)==0,
            'first_scored_plan_max_abs_diff':e[0] if e else None,
            'first_input_trace':trace[0],'replay_input_trace_sha256':sha(ih),
            'historical_score_sha256':sha(dir_source/oid),'replay_score_sha256':sha(dir_check/oid),
            'historical_plans_sha256':sha(dir_source/name),'replay_plans_sha256':sha(dir_check/name),
            'new_elapsed_seconds':statuses['elapsed_s']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if not a.replay.resolve().is_relative_to(ROOT/'runs') or not a.out.resolve().is_relative_to(ROOT):
        p.error('The replay and comparison belong in the project runtime')
    st=read(a.replay/'attempt_status.json')
    if st['token']!='0027991369e05ab2' or st['policy']!='il-base':
        p.error('The designated historical unedited IL baseline is required')
    orig=TEAM/'episodes/0027991369e05ab2_il_base_ppu_official_config_seed0'
    result=compare(orig,a.replay)
    if a.out.exists():
        raise FileExistsError(a.out)
    atomic(a.out,result)
    print(json.dumps({k:result[k] for k in ('status','score_absolute_difference','same_scored_plan_frames',
          'aligned_plans','max_abs_replay_difference','new_elapsed_seconds')},indent=2))


if __name__=='__main__':
    main()
