"""Summarize gap-axis replay and uncertainty at the source-recording level."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import statistics

import numpy as np


def wide_sum(rows, path):
    return sum(read(row,path) for row in rows)


def read(row,path):
    for key in path:
        row=row[key]
    return row


def save(path,result):
    with path.open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')


def distribution(values):
    return dict(n=len(values), total=sum(values), mean=statistics.mean(values),median=statistics.median(values),
                max=max(values),min=min(values)) if values else dict(n=0)


def clustered_ratio(rows, profile, a, b):
    if not rows:
        return None
    tuples=defaultdict(lambda: [0.,0.,0])
    path=lambda m:(profile,'policies',m,'calls')
    for row in rows:
        q=tuples[(row['corpus'],row['recording'])]
        q[0]+=read(row,path(a)); q[1]+=read(row,path(b)); q[2]+=1
    data=defaultdict(list)
    for (corpus,recording),(x,y,n) in sorted(tuples.items()):
        data[corpus].append((x,y,n))
    def bootstrap(equal):
        rng=np.random.default_rng(12012026)
        first,second=np.zeros(20000),np.zeros(20000)
        aa=bb=0.
        for records in data.values():
            v=np.asarray(records)
            d=v[:,2] if equal else 1
            x,y=v[:,0]/d,v[:,1]/d
            aa+=x.sum();bb+=y.sum()
            ids=rng.integers(0,len(v),size=(len(first),len(v)))
            first+=x[ids].sum(axis=1);second+=y[ids].sum(axis=1)
        stats=dict(n_source_recordings=len(tuples),saving=1-aa/bb if bb else None,
                   interval95=np.quantile(1-first[second>0]/second[second>0],[.025,.975]).tolist() if (second>0).any() else None)
        return stats
    return dict(ratio_of_call_totals=bootstrap(False),equal_recording_weight=bootstrap(True),
                faster=sum(read(r,path(a))<read(r,path(b)) for r in rows),
                slower=sum(read(r,path(a))>read(r,path(b)) for r in rows),
                tied=sum(read(r,path(a))==read(r,path(b)) for r in rows))


def outcome(rows, profile):
    valid=[r for r in rows if r[profile]['compatible']]
    names=sorted({k for r in valid for k in r[profile]['policies']})
    methods={}
    pairs={}
    for name in names:
        called=[r for r in valid if name in r[profile]['policies']]
        vals=[r[profile]['policies'][name] for r in called]
        methods[name]=dict(calls=distribution([v['calls'] for v in vals]),time_s=distribution([v['replay_s'] for v in vals]),
                           stages=dict(sum([Counter(v['stages']) for v in vals],Counter())))
        for baseline in ('independent_bisection','local_bayes','shared_gbs'):
            if name!=baseline:
                pairs[f'{name}_over_{baseline}']=clustered_ratio([r for r in called if baseline in r[profile]['policies']],profile,name,baseline)
    return dict(compatible=len(valid),incompatible_cases=[r['case'] for r in rows if r not in valid],methods=methods,
                minimum_full_joint=distribution([r[profile]['exact_ex_post_joint']['minimum'] for r in valid]),
                minimum_full_local=distribution([r[profile]['exact_ex_post_local'] for r in valid]),
                minimum_winner_joint=distribution([r[profile]['exact_winner_joint']['minimum'] for r in valid]),
                minimum_winner_local=distribution([r[profile]['exact_winner_local']['minimum'] for r in valid]),
                minimum_certificate_s=distribution([r[profile]['certificate_s'] for r in valid]),
                comparisons=pairs)


def summarize(rows):
    return dict(cases=len(rows),recordings=len({r['recording'] for r in rows}),targets=wide_sum(rows,['output_bits']),
                native_failures=wide_sum(rows,['true_failures']),
                effective_columns=distribution([r['actions'] for r in rows]),nominal=outcome(rows,'nominal'),
                millimetre_guard=outcome(rows,'millimetre_guard'),
                distinct_threshold_cases=sum(r['coverage']['identical_strict_value_levels'] for r in rows),
                coverage={name:dict(sum([Counter(r['coverage'][name]) for r in rows],Counter()))
                          for name in ('nominal_cells','nominal_eligible_cells','guarded_inner_cells','guarded_outer_cells')},
                all_columns_route_eligible=sum(r['coverage']['all_columns_route_eligible'] for r in rows),
                all_columns_prefix_geometry=sum(r['coverage']['all_columns_are_prefix_geometry'] for r in rows),
                guarded_exact_without_collar=sum(r['coverage']['guarded_exact_without_collar'] for r in rows),
                nominal_guard_interpretation_failures={
                    'nominal_foreground_cells':sum(len(r['offline_true_gap_audit']['nominal_foreground_native_mismatch']) for r in rows),
                    'millimetre_foreground_cells':sum(len(r['offline_true_gap_audit']['guard_foreground_native_mismatch']) for r in rows),
                    'case_alignment':sum(not r['offline_true_gap_audit']['model_alignment_within_1e7'] for r in rows),
                    'case_eligible_background_at_true_gap':sum(not r['offline_true_gap_audit']['all_eligible_columns_fit_true_gap'] for r in rows),
                },independent_sat={k:wide_sum(rows,['independent_sat',k]) for k in ('projected_time_tests','boundary_roundoff_disagreements')},
                timing_s=dict(geometry=distribution([r['geometry_s'] for r in rows]),
                              independent_sat=distribution([r['independent_verification_s'] for r in rows]),
                              combined_per_record=distribution([r['timer_wall_s'] for r in rows])))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    args=p.parse_args()
    b=json.loads((args.input/'COMPLETE.json').read_bytes())
    assert sha256(args.manifest.read_bytes()).hexdigest()==b['input_manifest_sha256']
    raw=json.loads(args.manifest.read_bytes())
    expected=[e for e in raw['cases'] if e['split']==b['split']]
    assert len(expected)==b['expected_cohort']==b['selected_cases'] and b['anonymous_case_ids']==[r['case'] for r in expected]
    rows=[json.loads((args.input/(e['case']+'.json')).read_bytes()) for e in expected]
    assert all(r['case']==e['case'] and r['worlds']==e['worlds'] and r['actions']==e['actions'] for r,e in zip(rows,expected))
    prefix=[r for r in rows if r['coverage']['pure_nominal_threshold_theorem']]
    exceptions=[r for r in rows if not r['coverage']['pure_nominal_threshold_theorem']]
    per_record=defaultdict(list)
    for r in rows:
        per_record[r['recording']].append(dict(case=r['case'],corpus=r['corpus'],actions=r['actions'],
                         prefix_theorem=r['coverage']['pure_nominal_threshold_theorem'],
                         nominal_calls={k:v['calls'] for k,v in r['nominal'].get('policies',{}).items()},
                         guarded_calls={k:v['calls'] for k,v in r['millimetre_guard'].get('policies',{}).items()}))
    out=dict(binding=b,all=summarize(rows),pure_prefix_route_eligible=summarize(prefix),exception_cases=summarize(exceptions),
             per_recording=dict(per_record),counterexamples=[dict(case=r['case'],recording=r['recording'],rows=r['counterexamples'])
                                                           for r in rows if r['counterexamples']],
             route_refusals=[dict(case=r['case'],recording=r['recording'],eligible=r['coverage']['eligible_actions'],
                                  actions=r['actions']) for r in rows if not r['coverage']['all_columns_route_eligible']])
    save(args.output,out)
    print(json.dumps(dict(cases=len(rows),recordings=len(per_record),threshold_cases=len(prefix),elapsed=b['wall_s'],
                          calls_all={k:v['calls'] for k,v in out['all']['nominal']['methods'].items()})))


if __name__=='__main__':
    main()
