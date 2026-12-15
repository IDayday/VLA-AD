"""Evaluate the three already fitted scalar controls on actual clean/moved world trajectories."""

import argparse

import numpy as np
import torch

from bc_g2_teacher_source_response import held_cache, synchronize, traces, world
from causal_interpolation_actor import BoundedAlpha, ORIGINAL_ALPHA, TASK, blend
from causal_interpolation_audit import OUT, digest, interval, read, verify, write


@torch.inference_mode()
def run(role):
    torch.set_num_threads(4)
    phases=OUT/f'paired-{role}.json'
    source=read(phases)
    dumped=OUT/f'paired-{role}-features.npz'
    verify(dumped,source['features'])
    cases,_,chosen,_,capture,roster,_=held_cache(role)
    with np.load(dumped,allow_pickle=False) as z:
        items={k:z[k] for k in ('features','hard','direct','teacher','case_ids')}
    if not np.array_equal(chosen,items['case_ids']):
        raise ValueError('The strict same original source pairs changed')
    spec=read(OUT/'source-feasibility.json')
    meta=OUT/'learned/complete.json'
    tracks={}
    coeff={}
    for label,entries in read(meta)['policy_checkpoints'].items():
        inferred=[]
        for binding in entries.values():
            path=TASK/binding['path']
            verify(path,binding['sha256'])
            saved=torch.load(path,map_location='cpu',weights_only=True)
            model=BoundedAlpha(len(saved['feature_center'])).eval()
            model.load_state_dict(saved['model'],strict=True)
            feat=(torch.from_numpy(items['features'])-saved['feature_center'])/saved['feature_scale']
            inferred.append(model(feat).numpy())
        coeff[label]=np.stack(inferred).mean(0).astype(np.float32)
    coeff['initial_one_third']=np.full(len(chosen)*2,ORIGINAL_ALPHA,np.float32)
    coeff['fitted_teacher_constant']=np.full(len(chosen)*2,spec['fit_best_constants']['teacher'],np.float32)
    for actor,alpha in coeff.items():
        tracks[actor]=blend(items['hard'],items['direct'],alpha).reshape(len(chosen),2,8,3)
    teachers=items['teacher'].reshape(len(chosen),2,8,3)
    recorded,measured_times=traces(cases,chosen)
    recording=np.asarray([cases[j]['recording'] for j in chosen])
    scores={label:{k:[] for k in ('response_teacher_m','response_recorded_m','moved_teacher_ade_m','moved_recorded_ade_m')}
            for label in coeff}
    for j,i in enumerate(chosen):
        logged=(measured_times[j]-measured_times[j].min())/1e6
        nominal=logged[:,:1]+np.arange(9)/2
        common=logged[:,0].max()+np.arange(1,9)/2
        common[-1]=min(common[-1],nominal[:,-1].min(),logged[:,-1].min())
        state=cases[i]['initial_states']
        def place(values):
            return np.stack([synchronize(world(np.vstack((np.zeros((1,3)),values[k])),state[k]),nominal[k],common)
                             for k in (0,1)])[...,:2]
        t=place(teachers[j])
        g=np.stack([synchronize(recorded[j,k],logged[k],common) for k in (0,1)])[...,:2]
        for label,current in tracks.items():
            p=place(current[j])
            for target,v in (('teacher',t),('recorded',g)):
                response=np.linalg.norm((p[1]-p[0])-(v[1]-v[0]),axis=-1).mean()
                ade=np.linalg.norm(p[1]-v[1],axis=-1).mean()
                scores[label][f'response_{target}_m'].append(response)
                scores[label][f'moved_{target}_ade_m'].append(ade)
    summary={name:{k:float(np.mean(x)) for k,x in v.items()} for name,v in scores.items()}
    contrasts={}
    for reference in ('initial_one_third','fitted_teacher_constant','recorded','permuted-teacher'):
        contrasts[reference]={k:interval(np.asarray(y)-scores[reference][k],recording) for k,y in scores['teacher'].items()}
    write(OUT/f'paired-{role}-learned.json',{'native_physical_pairs':len(chosen),'recordings':len(set(recording)),
          'reused_paired_oracle_analysis':digest(phases),'frozen_source_regression':digest(meta),
          'bound_causal_capture':digest(capture),'bound_same_original_roster':digest(roster),
          'frozen_actual_whole_policy':summary,'learned_teacher_minus_control':contrasts})
    print(role,len(chosen),contrasts['fitted_teacher_constant'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('role',choices=('design','confirm'))
    run(p.parse_args().role)
