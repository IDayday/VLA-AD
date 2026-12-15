"""Reconstruct official follow-up weights, then vary only their endpoint convention."""
import argparse
import csv
import gzip
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np

TASK=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(TASK/'src'))
from score_navsim import BINDING,HARD_MAPPING,load_cohort,load_mapping
from navhard_branch_effects import COMPARISONS,DEST,PRIMARY,digest


def read(p):
    return json.loads(p.read_bytes())


def kernel(starts,endpoint):
    diff=starts-endpoint
    unnormalized=np.exp(-np.square(diff).sum(axis=1)/.2)
    fallback=bool(np.isclose(unnormalized.sum(),0) or np.isnan(unnormalized.sum()))
    return (np.full(len(starts),1/len(starts)) if fallback else unnormalized/unnormalized.sum()),fallback


def main(extended=False):
    attribution=DEST/('navhard-bounded-branch-effects.json' if extended else 'navhard-branch-effects.json')
    source=read(attribution)
    cohort=load_cohort(BINDING.read_bytes(),'NAVHARD')
    branches=load_mapping(HARD_MAPPING.read_bytes(),cohort,cohort)
    assert len(branches)==225
    results={};raw={};arms={};initial=None
    for name,receipt in source['source'].items():
        per=TASK/receipt['per_request']
        native=per.parent.parent
        proof=read(native/'complete.json')
        assert digest(native/'complete.json')==receipt['complete'] and digest(per)==receipt['sha256']
        stored=np.load(native/'tokens.npy',allow_pickle=False)
        members=sorted(cohort)
        assert len(members)==5912 and digest(native/'tokens.npy')==proof['tokens_sha256']
        if not np.array_equal(stored,np.asarray(members,dtype=stored.dtype)) or len(set(stored))!=len(members):
            raise ValueError('The fixed-width auxiliary token index cannot be joined uniquely to the native input order')
        shortened=sum(t!=k for t,k in zip(members,stored,strict=True))
        state_file=per.with_name('states.npy')
        assert digest(state_file)==proof['models'][name]['files_sha256']['states.npy']
        states=np.load(state_file,mmap_mode='r')
        index={t:i for i,t in enumerate(members)}
        current={t:states[i,0,:3].copy() for t,i in index.items()}
        if initial is None:
            initial=current
        elif not all(np.array_equal(initial[t],current[t]) for t in initial):
            raise ValueError('The physical first pose differs across actors')
        issued=proof['predictions'][name]
        assert digest(Path(issued['file']))==issued['sha256']
        actions=read(Path(issued['file']))
        with gzip.open(per,'rt') as f:
            rows={r['token']:r for r in csv.DictReader(f)}
        assert set(members)==set(rows)==set(actions)
        groups=[];contexts={};group_names=[]
        uniform=[0,0];kernel_error=0.
        for parents,paired in branches.items():
            summaries=[]
            for t,kids in zip(parents,zip(*paired,strict=True),strict=True):
                s0=initial[t]
                c,s=np.cos(s0[2]),np.sin(s0[2])
                rotation=np.array([[c,-s],[s,c]])
                path=np.asarray(actions[t],np.float64)
                submitted=s0[:2]+rotation@path[-1,:2]
                tracked=states[index[t],-1,:2]
                starts=np.array([initial[k][:2] for k in kids])
                modelweights=np.array([float(rows[k]['weight']) for k in kids]);modelweights/=modelweights.sum()
                p,zero=kernel(starts,submitted)
                q,alternative_zero=kernel(starts,tracked)
                error=float(np.max(np.abs(p-modelweights)))
                kernel_error=max(kernel_error,error)
                if error>1e-7:
                    raise ValueError(f'Official kernel mismatch for {t}/{name}: {error}')
                uniform[0]+=zero;uniform[1]+=alternative_zero
                follow=np.array([float(rows[k]['score']) for k in kids])
                first=float(rows[t]['score'])
                summaries.append([100*first*(p@follow),100*first*(q@follow),np.linalg.norm(tracked-submitted),
                                  50*np.abs(p-q).sum(),100*zero,100*alternative_zero])
                contexts[t]={'starts_in_parent':((starts-s0[:2])@rotation).tolist(),
                             'submitted_local':path[:,:2].tolist(),'tracked_endpoint':((tracked-s0[:2])@rotation).tolist(),
                             'followup_tokens':kids,'official_weights':modelweights.tolist(),'tracked_endpoint_weights':q.tolist(),
                             'followup_scores':follow.tolist(),'first_score':first}
            groups.append(np.mean(summaries,axis=0))
            group_names.append(rows[parents[0]]['log_name'].rsplit('_',2)[0])
        g=np.stack(groups)
        official=proof['models'][name]['value']
        if abs(g[:,0].mean()-official)>1e-8:
            raise ValueError('Original official linked score failed its endpoint reconstruction')
        raw[name]=g;arms[name]=contexts
        results[name]={'official':official,'tracked_endpoint_sensitivity':float(g[:,1].mean()),
              'mean_endpoint_tracking_error_m':float(g[:,2].mean()),'mean_weight_TV_points':float(g[:,3].mean()),
              'uniform_fallback_submitted_parents':uniform[0],'uniform_fallback_tracked_parents':uniform[1],
              'official_kernel_max_abs_error':kernel_error,'fixed_width_index_shortened_identifiers':shortened,
              'native_row_order_verified_against_full_cohort_and_unique_serialized_prefix':True,'state_file_sha256':digest(state_file),'commands_sha256':issued['sha256']}
    logs,idx,count=np.unique(group_names,return_inverse=True,return_counts=True)
    assert len(logs)==34
    draws=np.random.default_rng(271834).multinomial(34,np.full(34,1/34),size=10000)
    def effect(x):
        boot=(draws@np.bincount(idx,weights=x))/(draws@count)
        return {'points':float(np.mean(x)),'ci95':np.quantile(boot,[.025,.975]).tolist()}
    differences={}
    for a,b in [key.split(' minus ',1) for key in source['decomposition']]:
        group=raw[a]-raw[b]
        differences[a+' minus '+b]={'official':effect(group[:,0]),'tracked_endpoint':effect(group[:,1]),
                                    'tracked_minus_official_contrast':effect(group[:,1]-group[:,0])}
    # Illustrative context is chosen solely by weight movement, before reading follow-up rewards.
    example_base='human-v2-e40-a33' if extended else 'six-hard-mean'
    example_arm='human-v2-e40-endpoint-fixed' if extended else PRIMARY
    base=arms[example_base];active=arms[example_arm]
    tokens=sorted(base)
    tv=np.array([.5*np.abs(np.array(base[k]['official_weights'])-active[k]['official_weights']).sum() for k in tokens])
    percentile=float(np.quantile(tv,.75))
    chosen=tokens[int(np.argmin(abs(tv-percentile)))]
    evidence={'scope':'Sensitivity on the same completed LQR trajectories, native current and follow-up scores, and stored 225 linked groups. Only the endpoint used by the Gaussian branch kernel changes. The tracked-endpoint calculation is nonofficial.',
              'official_kernel':'variance .1 m^2; uniform if the native unnormalized weight sum is close to zero',
              'group_count':225,'parent_frames':450,'recordings':34,'draws':10000,'seed':271834,'source_summary_sha256':digest(attribution),
              'native_recovery_scores_fixed':True,'full_token_order_sha256':sha256(('\n'.join(members)+'\n').encode()).hexdigest(),'policies':results,'paired_contrasts':differences,
              'illustrative_case':{'chosen_by':'nearest observed 75th percentile of total variation in the two hard readouts; outcomes never consulted',
                 'token':chosen,'weight_TV':float(tv[tokens.index(chosen)]),'population_q75':percentile,
                 **({'first_actor':example_arm,'second_actor':example_base} if extended else {}),('endpoint_fixed' if extended else 'v2_hard'):active[chosen],('one_third' if extended else 'joint_hard'):base[chosen]}}
    (DEST/('navhard-bounded-tracked-endpoints.json' if extended else 'navhard-tracked-endpoints.json')).write_text(json.dumps(evidence,indent=2,allow_nan=False)+'\n')
    print({k:(v['official'],v['tracked_endpoint_sensitivity'],v['mean_endpoint_tracking_error_m'],v['uniform_fallback_submitted_parents']) for k,v in results.items()})
    print(differences[example_arm+' minus '+example_base])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extended',action='store_true')
    main(parser.parse_args().extended)
