"""Score each released four-camera trajectory under aligned source-only native dynamics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import lzma
import multiprocessing
import os
from pathlib import Path
import pickle
import sys

import numpy as np

from gtrs_teacher_source import TASK,read,verify,write
import offset_native_cache as src
from offset_drivor_export import ROOT,SPEC,VERSIONS,root_data

PREDICTIONS=ROOT/'actual-release-predictions.json'
_STATES=None


def initialize():
    global _STATES
    _STATES=src.runtime()(2,navhard=True)


def ensure_data():
    spec=read(SPEC)
    predictions=read(PREDICTIONS)
    if predictions['physical_receipt']!=src.bind(SPEC) or [x['pair'] for x in predictions['actual_matched_pairs']]!=spec['cases']:
        raise ValueError('Actual DrivoR archive has different ground-truth source coverage')
    for version,release in spec['published_checkpoints'].items():
        model=predictions['real_policy_sources'][version]
        if release['sha256']!=model['checkpoint_sha256'] or model['upstream_commit']!=spec['upstream_commit']:
            raise ValueError('Mismatch of the two exact actual native release actors')
    return spec,predictions


def signed(signature):
    position=Path(signature['path'])
    verify(position,signature['sha256'])
    return position


def explore(item):
    record,actual=item
    position=actual['pair']['source_index']
    old=src.OUT/'fit/native-scores'/f"{record['moved']['token']}.json"
    if old.is_file():
        captured=read(old)
        if captured['source_index']!=position or captured['recording']!=record['recording']:
            raise ValueError('Cannot reuse a reconstructed cache for a different actual recorded image')
        built={k:(lzma.decompress(signed(v['exact_cache']).read_bytes()),v) for k,v in captured['states'].items()}
    else:
        built={k:src.build(record,k,_STATES,ROOT/'native-v2') for k in src.SCOPES}
    results={}
    for kind,skip in (('moved',False),('clean',False),('clean_no_filter',True)):
        side='moved' if kind=='moved' else 'clean'
        proof=actual['actual'][side]
        if built[side][1]['absolute_t0_us']!=proof['control']['t0_timestamp_us'] or built[side][1]['real_source_token']!=proof['control']['same_t0_token']:
            raise ValueError('The actual release command and native cache came from different clocks or origins')
        x={}
        for version in VERSIONS:
            plan=np.asarray(proof['predicted'][version]['actual_pose_sequence'],dtype=np.float64)
            x[version]=src.play(built[side][0],plan,_STATES,skip,trace=False)
        results[kind]=x
    commands={}
    for side in src.SCOPES:
        choices=actual['actual'][side]['predicted']
        a,b=(np.asarray(choices[k]['actual_pose_sequence']) for k in VERSIONS)
        gap=np.linalg.norm(a[...,:2]-b[...,:2],axis=-1)
        commands[side]={'mean_ego_local_xy_gap_m':float(gap.mean()),'max_ego_local_xy_gap_m':float(gap.max()),
                         'selected_release_slots':{k:d['proposal_index'] for k,d in choices.items()}}
    result={'scored':results,'same_source_caches':{k:v[1]['exact_cache'] for k,v in built.items()},
            'actual_input_motion_difference':commands,'recording':record['recording'],'source_index':position,
            'real_offset_m':record['offset_m']}
    loc=ROOT/'reactive-scenes'/f"{record['moved']['token']}.json"
    write(loc,result)
    return src.bind(loc)


def reactive():
    spec,data=ensure_data()
    cases=root_data()
    pairs=data['actual_matched_pairs']
    root=ROOT/'reactive-scenes'
    root.mkdir(exist_ok=True)
    requests=[(cases[i['pair']['source_index']],i) for i in pairs]
    with ProcessPoolExecutor(max_workers=min(6,len(os.sched_getaffinity(0))),initializer=initialize,
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        completed=list(pool.map(explore,requests))
    if len(completed)!=24:
        raise ValueError('The explicit true source panel was not fully evaluated')
    write(ROOT/'reactive-complete.json',{'native_cases':completed,'actual_two_releases':src.bind(PREDICTIONS),
        'source_only_reactive_noEC':True,'parent_score_config_original_and_same_human_filter':True,
        'has_held_original_rollouts':True})


def v1():
    spec,data=ensure_data()
    sys.path.insert(0,str(src.SCORE_WRAPPER))
    from score import runtime,scoring
    runtime(1)
    for key,name in (('NAVSIM_EXP_ROOT','py-v1'),('TMPDIR','tmp'),('MPLCONFIGDIR','mpl'),('XDG_CACHE_HOME','xdg')):
        p=ROOT/name
        p.mkdir(exist_ok=True)
        os.environ[key]=str(p)
    if np.__version__.startswith('1.'):
        sys.modules.setdefault('numpy._core.multiarray',np.core.multiarray)
    sampling,simulator,scorer,_=scoring(1)
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    out=[]
    for declared,row in zip(spec['cases'],data['actual_matched_pairs'],strict=True):
        official=signed(declared['official_parent_v1_cache'])
        cache=pickle.loads(lzma.decompress(official.read_bytes()))
        clean=row['actual']['clean']['control']
        if cache.ego_state.time_point.time_us!=clean['t0_timestamp_us'] or official.parent.name!=clean['same_t0_token']:
            raise ValueError('Old v1 cache is not of the exactly aligned original scene')
        outcomes={}
        for version in VERSIONS:
            p=row['actual']['clean']['predicted'][version]['actual_pose_sequence']
            source=np.asarray(p,dtype=np.float64)
            action=Trajectory(source,TrajectorySampling(num_poses=8,interval_length=.5))
            res=pdm_score(pickle.loads(lzma.decompress(official.read_bytes())),action,sampling,simulator,scorer)
            outcomes[version]=dict(PDMS=float(res.score),**{
                key:float(getattr(res,key)) for key in (
                    'no_at_fault_collisions','drivable_area_compliance','ego_progress','time_to_collision_within_bound',
                    'comfort','driving_direction_compliance')})
        out.append({'source_index':declared['source_index'],'recording':declared['recording'],
                    'native_official_v1_parent':src.bind(official),'clean_only_command_scores':outcomes})
    write(ROOT/'parent-v1-complete.json',{'source_pairs':len(out),'same_clean_matched_parent_native_v1_controls':out,
                'coverage_on_true_moved':0,'moved_horizon_issue':'Observed offset traffic from t0 through +4.0s; native v1 cache requires through +5.0s.',
                'actual_two_releases':src.bind(PREDICTIONS)})


def report():
    from source_clearance_screen import recording_bootstrap
    reactive=read(ROOT/'reactive-complete.json')
    v1=read(ROOT/'parent-v1-complete.json')
    cases=[read(signed(x)) for x in reactive['native_cases']]
    if [a['source_index'] for a in cases]!=[b['source_index'] for b in v1['same_clean_matched_parent_native_v1_controls']]:
        raise ValueError('Native variants do not cover the same 24 exact source recordings')
    originals=np.asarray([a['recording'] for a in cases])
    delta={}
    output={}
    mode='source_Diagnostic_noEC'
    for phase in ('clean','moved','clean_no_filter'):
        matrices={k:np.asarray([r['scored'][phase][k][mode] for r in cases]) for k in VERSIONS}
        d=100*(matrices['v2']-matrices['v1'])
        delta[phase]=d
        components={}
        for k in cases[0]['scored'][phase]['v1']['native_components']:
            y=np.asarray([100*(x['scored'][phase]['v2']['native_components'][k]-x['scored'][phase]['v1']['native_components'][k])
                            for x in cases])
            components[k]={'difference_pp':float(y.mean()),**recording_bootstrap(y,originals)}
        output[phase]={'native_reactive_noEC_percent':{k:float(v.mean()*100) for k,v in matrices.items()},
                 'v2_minus_v1_pp':float(d.mean()),**recording_bootstrap(d,originals),
                 'wins_ties_losses':[int((d>0).sum()),int((d==0).sum()),int((d<0).sum())],
                 'native_component_differences':components}
    raw=delta['moved']-delta['clean_no_filter']
    paired=100*np.asarray([r['clean_only_command_scores']['v2']['PDMS']-r['clean_only_command_scores']['v1']['PDMS']
                        for r in v1['same_clean_matched_parent_native_v1_controls']])
    output['moved_benefit_vs_exact_same_filter_clean']={'difference_pp':float(raw.mean()),**recording_bootstrap(raw,originals)}
    output['parent_native_v1']={'v2_minus_v1_pp':float(paired.mean()),**recording_bootstrap(paired,originals)}
    write(ROOT/'native-results.json',{'source_cases':len(cases),'distinct_original_recordings':len(set(originals)),
           'ids':src.bind(SPEC),'original_v1_scores':src.bind(ROOT/'parent-v1-complete.json'),
           'physical_reactive_scores':src.bind(ROOT/'reactive-complete.json'),'results':output,
           'isolated_offset_trajectory_different':{x:int(sum(r['actual_input_motion_difference'][x]['max_ego_local_xy_gap_m']>.01 for r in cases))
                                           for x in src.SCOPES},
           'no_NavHard_target_results':'independent source-only diagnostic with same initial cameras and routes per release; NavHard two stage unmeasured'})
    print(output,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('step',choices=('reactive','v1','report'))
    {'reactive':reactive,'v1':v1,'report':report}[p.parse_args().step]()
