"""Bind the one source-trained DAC tie-breaker and verify full native NAVSIM commands."""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from gtrs_append_learning import OUT as STUDY, SEEDS, source
from gtrs_append_transfer_assess import learn
from gtrs_dac_tie_actor import BASE, NAME, RULE, Reader
from gtrs_teacher_source import TASK, digest, read, utc, verify, write
from source_clearance_screen import recording_bootstrap

OUT = STUDY/'native-dac-tie'
LOCK = OUT/'frozen-policy.json'
NAV = OUT/'official/TEST'
REFERENCE = TASK/'runtime/edge-evening/policies/anchor-bc-mean-joint-a33/hug-entry.json'
BASE_REPORT = TASK/'runtime/edge-target-explore/anchor-probe/NAVTEST'


def eligible_recording_gain():
    for p in (STUDY/'learning-curve.json',STUDY/'learning-curve-local.json'):
        if p.is_file():
            data=read(p)
            if data['status']!='SOURCE_STUDENT_PREFERENCE_GAIN' or data['held']['physical_15cm_pairs']!=480:
                raise ValueError('The initial source-only study did not pass the stated learning gate')
            return p,data
    raise FileNotFoundError('Need the measured source learning results')


def freeze():
    OUT.mkdir(exist_ok=True)
    if LOCK.is_file():
        raise FileExistsError('A separate candidate would violate the one-readout freeze')
    torch.set_num_threads(3)
    cert, rows=source()
    prior,results=eligible_recording_gain()
    if results['source_roster']!=cert['roster']:
        raise ValueError('Wrong physically enrolled 2048+384 sample')
    labels=STUDY/'labels-accepted.json'
    scored=read(labels)
    packed=STUDY/'commands.npz'
    with np.load(packed,allow_pickle=False) as p:
        m=p['candidate_id']>=0
        fit=np.flatnonzero([r['split']=='fit' for r in rows])
        target=np.zeros_like(p['native_dac'])
        features=p['latent']
        for i,r in enumerate(rows):
            if scored['rows'][str(i)]['token']!=r['token']:
                raise ValueError('Source candidate list changed')
            target[i,m[i]]=scored['rows'][str(i)]['dac_logits']
    # Capture the fitted network from the still-signed learning routine, using its first prespecified seed.
    networks=[]
    sequential=torch.nn.Sequential
    def preserve(*layers):
        net=sequential(*layers)
        networks.append(net)
        return net
    with patch.object(torch.nn,'Sequential',preserve):
        model_score, scale=learn(features,m,target,fit,SEEDS[0],'relative-teacher-logit')
    if len(networks)!=1:
        raise ValueError('Unexpected fit architecture')
    sample=torch.from_numpy(features[fit][m[fit]])
    mean,std=sample.mean(0),sample.std(0).clamp_min(.01)
    with torch.inference_mode():
        inferred=networks[0]((torch.from_numpy(features)-mean)/std).squeeze(-1).numpy()
    np.testing.assert_array_equal(inferred,model_score)
    weight=OUT/'student.pt'
    torch.save({'weights':networks[0].state_dict(),'mean':mean,'std':std},weight)
    actor=read(REFERENCE)
    for name in ('plugin','weights'):
        verify(Path(actor[name]),actor[name+'_sha256'])
    generator=TASK/'runtime/edge-proposal-transfer/full/trained/sft-g2/winner-271011/weights.pt'
    before=read(TASK/'runtime/edge-scale-support/actions-complete.json')
    six=TASK/'runtime/edge-scale-support/trained/six-components/complete.json'
    verify(generator,before['weights_sha256'])
    if before['weights_sha256']!=read(six)['identity']['base_sha256']:
        raise ValueError('Native timed source and deployed six-component proposals use different generators')
    identity=[REFERENCE,Path(actor['plugin']),Path(actor['weights']), prior, labels, weight, six, generator,
              Path(__file__),Path(__file__).with_name('gtrs_dac_tie_actor.py'),
              Path(__file__).with_name('gtrs_append_transfer_assess.py'),packed]
    rule={'rule':RULE,'identity':{str(x.relative_to(TASK)):digest(x) for x in identity},
          'base':{'program':str(Path(actor['plugin']).relative_to(TASK)),'configuration':str(Path(actor['weights']).relative_to(TASK))},
          'student':str(weight.relative_to(TASK)), 'training_seed':SEEDS[0],'training_size':len(fit),'training_scale':scale,
          'scope':'The one authorized source-only conservative tie-break; retain the old physics, proposal generator, joint base scores and BC blend. No closed-loop selection.',
          'created_utc':utc()}
    write(LOCK,rule)
    write(OUT/'hug-entry.json',{'kind':'anchor-match','method':NAME,
          'plugin':str(Path(__file__).with_name('gtrs_dac_tie_actor.py')),'plugin_sha256':digest(Path(__file__).with_name('gtrs_dac_tie_actor.py')),
          'weights':str(LOCK),'weights_sha256':digest(LOCK)})


def export():
    sys.path[:0]=[str(TASK/'src/edge_proposals'),str(TASK/'src/edge_evening'),str(TASK/'src')]
    from full_eval import external_observation

    torch.set_num_threads(6)
    readout=Reader(LOCK)
    source_path=BASE_REPORT/(BASE+'.json')
    verify(source_path,read(BASE_REPORT/'exports.json')['outputs'][BASE])
    original=read(source_path)
    features,aux,enrolled=external_observation('sft-g2','TEST')
    tokens=features.tokens.tolist()
    if len(tokens)!=12146 or set(tokens)!=set(original):
        raise ValueError('Need identical original 12146 scene NAVTEST set')
    near=np.array([original[token] for token in tokens],dtype=np.float32)
    NAV.mkdir(parents=True,exist_ok=True)
    old,error,outputs=[],[],[]
    all_meta=[]
    for start in range(0,len(tokens),48):
        ix=np.arange(start,min(start+48,len(tokens)))
        x=features.gather(ix)
        result=readout.details(x['z'],x['query'],aux[ix])
        outputs.append(result['poses'])
        error.append(float(np.max(abs(result['baseline']-near[ix]))))
        old.extend(result['old_slot'].tolist())
        all_meta.extend({'old_slot':int(result['old_slot'][j]),'new_slot':int(result['new_slot'][j]),
                         'near_choices':int(result['allowed'][j]),'student_margin':float(result['margin'][j])}
                        for j in range(len(ix)))
    if max(error)>7e-5:
        raise ValueError(f'Repeating the original single generator produced changed BC actions: {max(error)}')
    prediction=np.concatenate(outputs)
    displacement=np.linalg.norm(prediction[...,:2]-near[...,:2],axis=-1).max(-1)
    changes=[i for i,m in enumerate(all_meta) if m['new_slot']!=m['old_slot']]
    for i,row in enumerate(all_meta):
        row['physical_displacement_m']=float(displacement[i])
    path=NAV/(NAME+'.json')
    write(path,dict(zip(tokens,prediction.tolist(),strict=True)))
    write(NAV/'decision-trace.json',dict(zip(tokens,all_meta,strict=True)))
    write(NAV/'exports.json',{'rows':len(tokens),'bound':digest(LOCK),'files':{NAME:digest(path)},'aliases':{NAME:NAME},
        'original_bc_prediction_sha256':digest(source_path),'same_reexecuted_baseline_max_error':max(error),
        'decision_trace_sha256':digest(NAV/'decision-trace.json'),'causal_features':enrolled,
        'different_candidate_slots':len(changes),'changed_over_cm':{str(n):int(np.sum(displacement>n/100.)) for n in (1,5,10,25)},
        'largest_final_plan_position_difference_m':float(np.max(displacement))})


def score(protocol):
    sys.path[:0]=[str(TASK/'src/edge_evening'),str(TASK/'src')]
    import official
    official.ROOT=OUT
    official.score('TEST',protocol)


def compare():
    from source_clearance_full_pair import load
    full={}
    for proto in ('v2','v1'):
        before,old,_=load(BASE_REPORT/proto,BASE)
        after,new,_=load(NAV/('native-'+proto),NAME)
        ids=sorted(old)
        if len(ids)!=12146 or old.keys()!=new.keys() or any(
                (old[t].get('log_name'),old[t].get('start_time'))!=(new[t].get('log_name'),new[t].get('start_time')) for t in ids):
            raise ValueError('These effects require complete matched native reference and candidate observations')
        if proto=='v2':
            groups=np.array([old[t]['log_name'].rsplit('_',2)[0] for t in ids])
        raw={}
        trace=read(NAV/'decision-trace.json')
        switched=np.array([trace[t]['old_slot']!=trace[t]['new_slot'] for t in ids])
        for field in ('score','drivable_area_compliance','ego_progress','no_at_fault_collisions'):
            a,b=(np.array([float(m[t][field] or 'nan') for t in ids]) for m in (new,old))
            okay=np.isfinite(a)&np.isfinite(b)
            if not np.array_equal(np.isfinite(a),np.isfinite(b)):
                raise ValueError('Unmatched metric support in full native observations')
            change=100*(a-b)
            raw[field]={'old':float(100*b[okay].mean()),'new':float(100*a[okay].mean()),'delta_points':float(change[okay].mean()),
                        **recording_bootstrap(change[okay],groups[okay]),
                        'improved':int((change[okay]>1e-9).sum()),'degraded':int((change[okay]<-1e-9).sum()),
                        'switched_subset_delta_points':float(change[okay&switched].mean()) if (okay&switched).any() else None}
        if abs(raw['score']['delta_points']-(after['value']-before['value']))>1e-8:
            raise ValueError('Native metric math differs from official result')
        full[proto]={'metrics':raw,'baseline_receipt':digest(BASE_REPORT/proto/'complete.json'),
                     'new_native_receipt':digest(NAV/('native-'+proto)/'complete.json'),'new':after['value'],'old':before['value']}
    write(NAV/'native-comparison.json',{'status':'EXACT_FULL_NATIVE_BOTH_NAVSIM_HELPERS', 'n':12146,'protocols':full,
         'qualified_A':full['v1']['new']>=94.,'qualified_B':full['v2']['new']>=92.,
         'held_first_source_seed':read(LOCK)['training_seed'],'actions':read(NAV/'exports.json'),
         'actor':digest(LOCK),'scope':'One post-source, frozen, 12146-scene attempt. Primary paired comparison uses all scenes.'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('freeze','export','v1','v2','compare'))
    args=p.parse_args()
    if args.stage in ('v1','v2'):
        score(args.stage)
    else:
        globals()[args.stage]()
