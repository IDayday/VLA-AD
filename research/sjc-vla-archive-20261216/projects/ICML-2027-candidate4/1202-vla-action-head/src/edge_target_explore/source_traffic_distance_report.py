"""Compare binary native ties, physical gaps and independent held teacher rankings."""

import argparse
from itertools import combinations

import numpy as np

from source_traffic_distance import K, ROOT, M, TICKS, bind, lock, read, unchanged
from post_interpolation_train import weighted_ci


PAIRS=np.array(list(combinations(range(K),2)))


def native_cross(value,native):
    available=np.isfinite(value)
    contact=(value<=1e-9)&available
    return {'available_commands':int(available.sum()),'without_this_obstacle_class':int((~available).sum()),
            'zero_distance':int(contact.sum()),'native_field_failed':int((native<1-1e-7).sum()),
            'geometry_zero_native_pass':int((contact&(native>=1-1e-7)).sum()),
            'geometry_positive_native_failure':int((available&~contact&(native<1-1e-7)).sum())}


def options(data,rows,actual,offset):
    slot=np.arange(K)+int(actual)*K
    lo,hi=PAIRS.T
    rec=data['recordings'][rows]
    distance=data['distance_m'][rows][:,slot,0,offset]
    native=data['native'][rows][:,slot]
    valid=data['valid'][rows][:,slot]
    progress=data['route_progress_m'][rows][:,slot]
    stopped=data['stopped_fraction'][rows][:,slot]
    d1,d2=distance[:,lo],distance[:,hi]
    covered=np.isfinite(d1)&np.isfinite(d2)
    effect=np.zeros_like(d1)
    np.subtract(d1,d2,out=effect,where=covered)
    compare=(valid[:,lo]&valid[:,hi]&covered&(np.minimum(d1,d2)<=3)&(np.abs(effect)>=.5)
             &(native[:,lo,:2]==native[:,hi,:2]).all(-1)&(np.abs(native[:,lo,2]-native[:,hi,2])<=.01))
    farther=np.where(effect>=0,lo,hi)
    nearer=np.where(effect>=0,hi,lo)
    i=np.arange(len(rec))[:,None]
    delta=progress[i,farther]-progress[i,nearer]
    stopping=stopped[i,farther]-stopped[i,nearer]
    scenes=compare.any(1)
    route_kept=compare&(delta>=-.5)
    native_view={'dynamic_clearance_vs_native_NC':native_cross(distance[valid],native[...,0][valid]),
                 'static_clearance_vs_native_NC':native_cross(data['distance_m'][rows][:,slot,1,offset][valid],native[...,0][valid]),
                 'dynamic_projected_contact_vs_native_TTC':native_cross(
                     data['distance_m'][rows][:,slot,0,1:].min(axis=-1)[valid],native[...,1][valid])}
    key={'scenes':len(rows),'recordings':len(set(rec)),'native_field_contact_crosschecks':native_view,
         'tie_has_material_gaps':int(scenes.sum()),'recordings_with_material_gaps':len(set(rec[scenes])),
         'eligible_pairs':int(compare.sum()),'scenes_where_farther_keeps_half_meter_route_progress':int(route_kept.any(1).sum()),
         'median_distance_increase_m':float(np.median(np.abs(effect[compare]))) if compare.any() else None,
         'median_farther_minus_nearer_route_progress_m':float(np.median(delta[compare])) if compare.any() else None,
         'farther_loses_more_than_half_meter_progress_pairs':int((compare&(delta<-.5)).sum()),
         'farther_ego_stop_fraction_increases_25pp_pairs':int((compare&(stopping>=.25)).sum()),'ranking':{}}
    for name in ('w4s','gtrs'):
        log=data[name+'_log_scores'][rows][:,slot]
        expanded=np.concatenate((log,log.mean(axis=2,keepdims=True)),axis=2)
        arms={}
        for j,metric in enumerate((*M[:2],'mean_log_safety_probability')):
            left,right=expanded[i,farther,j],expanded[i,nearer,j]
            observed=compare&np.isfinite(left)&np.isfinite(right)
            if not observed.any():
                continue
            count=observed.sum(1)
            ok=np.where(left>right+1e-9,1.,np.where(right>left+1e-9,0.,.5))*observed
            per_scene=np.zeros(len(rows))
            np.divide(ok.sum(1),count,out=per_scene,where=count>0)
            arms[metric]={**weighted_ci(per_scene,(count>0).astype(float),rec),
                          'actual_paired_slots':int(observed.sum()),'score_tied_pairs':int((observed&(np.abs(left-right)<=1e-9)).sum())}
        key['ranking'][name]=arms
    return key


def summarize(smoke):
    frozen=lock()
    home=ROOT/('engineering' if smoke else 'formal')
    raw=home/'tracks.npz'
    science=read(home/'measured.json')
    roster=home/'roster.json'
    if science['measurements']!=bind(raw) or science['roster']!=bind(roster) or read(roster)['registration']!=frozen:
        raise ValueError('Continuous spacing and frozen matched traffic observations differ')
    with np.load(raw,allow_pickle=False) as file:
        data={key:file[key] for key in file.files}
    out={}
    for split in ('fit','held'):
        membership=data['role']==int(split=='held')
        by_sample={'unique':membership,'natural':membership&data['membership'][:,0],'near':membership&data['membership'][:,1]}
        out[split]={}
        for label,status in by_sample.items():
            rows=np.flatnonzero(status)
            out[split][label]={kind:{str(t/10):options(data,rows,kind=='actual_command',j) for j,t in enumerate(TICKS)}
                               for kind in ('original_slot','actual_command')}
    support=out['held']['unique']['actual_command']['0.0']
    verifiable=support['tie_has_material_gaps']>=20 and support['recordings_with_material_gaps']>=8
    ranking={}
    for key in ('w4s','gtrs'):
        outcome=support['ranking'][key].get('mean_log_safety_probability',{})
        wants=(outcome.get('observed_scenes',0)>=20 and outcome.get('observed_recordings',0)>=8
               and outcome.get('recording_bootstrap_95',[0])[0]>.5)
        ranking[key]=bool(wants)
    result={'frozen':frozen,'measured':bind(home/'measured.json'),'physical_layer':out,
            'physical_tie_material_coverage':verifiable,'independent_held_ranking_signal':ranking,
            'exact_GTRS_coverage':{k:science[k] for k in ('GTRS_exact_original_actions','GTRS_exact_actual_commands')},
            'max_actual_native_parity_error':science['maximum_NATIVE_score_error'],
            'teacher_protocol':'Exact original W4S or its same original slot score carried into actual action. GTRS exact trajectory only.',
            'scope':'ENGINEERING' if smoke else 'HELD_SOURCE_PHYSICAL_DIAGNOSTIC_ONLY'}
    unchanged(home/'accepted.json',result)
    print({k:v for k,v in result.items() if k!='physical_layer'},flush=True)
    print('actual held current distance',support,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    args=cli.parse_args()
    summarize(args.smoke)
