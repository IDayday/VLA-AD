"""Census of actual source risk and sampling with known original-population weights."""

import argparse
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import post_interpolation as ordinary
from anchor_actor import Actor
from anchor_explore import TASK, digest, read, unchanged
from bc_expand import SOURCE, array, atomic_file, bind, mapper, verified_npy
from bc_permutation_actor import eligibility


ROOT = TASK/'runtime/edge-target-explore/post-interpolation-enriched'
SCALE = TASK/'runtime/edge-scale-support'
DENSE = TASK/'runtime/edge-dense-opportunity/data'
PLAN = TASK/'research/edge-post-interpolation-enriched.md'
SEED = 271627
ARMS = ('v1','v2')
STRATA = ('B_risky_has_original_alternative','B_risky_no_original_alternative','W4S_warning_on_safe_slot','remaining')
ROLE = ('fit','held')
QUOTA = ((320,256,160,256),(160,96,100,128))
NATURAL = (512,256)
EXPECTED_SLOTS = np.asarray([f'current-student-slot-{slot:02}' for slot in range(64)])
M = ordinary.METRICS
K = ordinary.KEEP
EPS = ordinary.EPS


def prepare():
    base = read(ordinary.BASE)
    proof = read(DENSE/'complete.json')
    q = DENSE/'prior.npy'
    packed = SCALE/'packed/complete.json'
    if (proof['reference']!=digest(TASK/'delivery/edge-g2-94-92/weights/six-components.pt')
            or proof['source']!=digest(packed) or proof['parts']['prior']!=digest(q)):
        raise ValueError('The source slot admissions require the learned scores of the exact original scorer')
    frozen = {'plan':bind(PLAN),'code':bind(Path(__file__)),'ordinary_B':bind(ordinary.BASE),
              'captured_full_actions':bind(SCALE/'actions-complete.json'),'packed':bind(packed),
              'prior':bind(q),'prior_receipt':bind(DENSE/'complete.json'),'source_selection_seed':SEED,
              'fit_recordings':65,'held_recordings':20,'caps_by_role':[list(s) for s in QUOTA],
              'natural_by_role':list(NATURAL),'soft_original_warning_probability':.6}
    unchanged(ROOT/'frozen.json',frozen)
    return base,frozen


def pooled_inputs():
    base,locked=prepare()
    meta=read(SOURCE/'complete.json')
    rows=verified_npy(SOURCE,meta,'fit-rows.npy')
    tokens=array('TRAIN','token')[rows].astype(str)
    recordings=array('TRAIN','session')[rows].astype(str)
    frozen=read(TASK/locked['packed']['path'])
    order=SCALE/'packed/tokens.npy'
    if (len(rows),len(set(tokens)),len(set(recordings)))!=(72075,72075,85) or digest(order)!=frozen['files']['tokens.npy'] or not np.array_equal(
        tokens,np.load(order,allow_pickle=False).astype(str)
    ):
        raise ValueError('Unexpected original source training observations')
    return base,locked,frozen,rows,tokens,recordings


def shard(root,number,frozen,locked):
    folder=SCALE/root
    physical=folder/'actions.npz'
    source=read(folder/'complete.json')
    packed=frozen['source_shards'][str(number)]
    if packed['capture']!=digest(folder/'complete.json') or source['actions_sha256']!=digest(physical):
        raise ValueError('The actual candidate slot bank changed')
    with np.load(physical,allow_pickle=False) as items:
        keys=items['tokens'].astype(str)
        poses=items['poses']
    values=[]
    for protocol in ARMS:
        here=folder/('native-'+protocol)
        file=here/'complete.json'
        native=read(file)
        if (digest(file)!=packed['native'][protocol] or native['candidates_per_scene']!=64
                or any(digest(here/key)!=native['files_sha256'][key] for key in ('metrics.npy','tokens.npy','candidate_ids.npy'))
                or not np.array_equal(np.load(here/'tokens.npy',allow_pickle=False).astype(str),keys)
                or not np.array_equal(np.load(here/'candidate_ids.npy',allow_pickle=False),np.tile(EXPECTED_SLOTS,(len(keys),1)))):
            raise ValueError('The signed native labels come from a different physical proposal slot')
        fields=[native['metric_names'].index(k) for k in M]
        value=np.load(here/'metrics.npy',mmap_mode='r',allow_pickle=False)[...,fields]
        values.append(value)
    w4s=folder/'teacher-logits.npy'
    teacher=read(folder/'teacher-complete.json')
    if (teacher['logits_sha256']!=digest(w4s) or teacher['actions_sha256']!=source['actions_sha256']
            or packed['soft']!=digest(folder/'teacher-complete.json')):
        raise ValueError('The original World4Scorer needs the same captured student actions')
    axes=[teacher['logit_names'].index(k) for k in M[:2]]
    probability=locked['soft_original_warning_probability']
    warnings=(np.load(w4s,mmap_mode='r',allow_pickle=False)[...,axes]<np.log(probability/(1-probability))).any(-1)
    return keys,poses,np.stack(values,axis=2),warnings


@torch.inference_mode()
def reference(data, actor, positions):
    result=[]
    aux=array('TRAIN','aux')
    for start in range(0,len(positions),32):
        part=positions[start:start+32]
        cache=data.gather(part)
        inputs=actor.model.observations(cache['z'],cache['query'],torch.from_numpy(aux[part]))
        raw=torch.stack([m(*inputs) for m in actor.references],1)
        result.append(actor.core.decode(actor.core.encode(raw).mean(1)).numpy())
    return np.concatenate(result)


def good_alternative(values,base,allowed):
    at_least=(values[...,:2]>=base[:,:1,:2]-EPS).all(-1)
    better=(values[...,:2]>base[:,:1,:2]+EPS).any(-1)
    progress=values[...,2]>=.95*base[:,:1,2]-EPS
    return allowed&at_least&better&progress


def scan(smoke=False):
    base,locked,frozen,a,tokens,recordings=pooled_inputs()
    torch.set_num_threads(4)
    lookup={k:i for i,k in enumerate(tokens)}
    conf=np.load(TASK/locked['prior']['path'],mmap_mode='r',allow_pickle=False)
    roster=np.array(sorted(set(recordings),key=lambda r:sha256(f'{SEED}/recording/{r}'.encode()).digest()))
    roles=np.where(np.isin(recordings,roster[:65]),0,1)
    data,actor=mapper('TRAIN'),Actor(ordinary.BASE)
    actions=read(TASK/locked['captured_full_actions']['path'])['receipts_sha256']
    accepted=np.zeros(len(tokens),bool)
    failed=np.zeros((len(tokens),2),bool)
    candidates=np.zeros_like(failed)
    retained=np.zeros_like(failed)
    source_slot=np.full(len(tokens),-1,dtype=np.int64)
    warning=np.zeros(len(tokens),bool)
    known=np.zeros(len(tokens),bool)
    eligible_size=np.zeros(len(tokens),np.int64)
    original_learned_winner_fails=np.zeros_like(failed)
    for no,key in enumerate(sorted(actions)):
        if smoke and no:
            break
        keys,paths,metrics,soft=shard(key,no,frozen,locked)
        ix=np.asarray([lookup[t] for t in keys],dtype=int)
        if smoke:
            ix,paths,metrics,soft=(x[:48] for x in (ix,paths,metrics,soft))
        q=conf[ix]
        admissible=eligibility(q,base['rule'])
        if known[ix].any():
            raise ValueError('A full source candidate observation was duplicated')
        known[ix]=True
        safe=(metrics[...,:2]>=1-EPS).all(-1)
        warning[ix]=(admissible&soft&safe[...,1]).any(1)
        eligible_size[ix]=admissible.sum(1)
        ordinary_winner=q.mean(-1).argmax(1)
        original_learned_winner_fails[ix]=~safe[np.arange(len(ix)),ordinary_winner]
        # All other rows are guaranteed safe before interpolation for either possible B slot.
        chosen=np.flatnonzero((admissible[...,None]&~safe).any(axis=(1,2)))
        accept=ix[chosen]
        if not len(chosen):
            continue
        refs=reference(data,actor,a[accept])
        slots,n,_,_,_=ordinary.candidates(paths[chosen],q[chosen],refs,base['rule'])
        source_slot[accept]=slots[:,0]
        accepted[accept]=True
        for i,_ in enumerate(ARMS):
            original=metrics[chosen,:,i]
            winner=original[np.arange(len(chosen)),slots[:,0]]
            failed[accept,i]=(winner[:,:2]<1-EPS).any(-1)
            support=good_alternative(original,winner[:,None],admissible[chosen])
            candidates[accept,i]=failed[accept,i]&support.any(1)
            reta=support[np.arange(len(chosen))[:,None],slots]
            retained[accept,i]=failed[accept,i]&(reta&(np.arange(K)[None]<n[:,None])).any(1)
    if not smoke and not known.all():
        raise ValueError('The native screening census must cover the complete original A')
    selected_stratum=np.where(candidates[:,1],0,np.where(failed[:,1],1,np.where(warning,2,3)))
    natural_sample=np.zeros(len(tokens),bool)
    enriched_sample=np.zeros(len(tokens),bool)
    expand_weight=np.zeros(len(tokens),np.float64)
    shares={}
    for j,r in enumerate(ROLE):
        eligible_rows=np.flatnonzero(known&(roles==j))
        natural_sample[np.random.default_rng(np.random.SeedSequence([SEED,j,91])).choice(
            eligible_rows,min(len(eligible_rows),NATURAL[j]),replace=False)]=True
        shares[r]={}
        for group,label in enumerate(STRATA):
            pop=np.flatnonzero(known&(roles==j)&(selected_stratum==group))
            take=min(len(pop),QUOTA[j][group])
            rows=np.random.default_rng(np.random.SeedSequence([SEED,j,group])).choice(pop,take,replace=False)
            enriched_sample[rows]=True
            if take:
                expand_weight[rows]=len(pop)/take
            shares[r][label]={'original_pool':len(pop),'sampled':len(rows),'sampled_recordings':len(set(recordings[rows]))}
    output=ROOT/('engineering' if smoke else 'A')
    output.mkdir(exist_ok=True,parents=True)
    path=output/'census.npz'
    fields={'tokens':tokens,'recordings':recordings,'source_positions':a,'role':roles,'known':known,
            'admitted':eligible_size,'source_slot':source_slot,'native_fails':failed,'native_possible_alt':candidates,
            'retained_top8_possible_alt':retained,'original_learned_winner_fails':original_learned_winner_fails,
            'W4S_warns':warning,'stratum':selected_stratum,'natural':natural_sample,'stratified':enriched_sample,'weight':expand_weight}
    if not path.exists():
        atomic_file(path,lambda f:np.savez_compressed(f,**fields))
    else:
        with np.load(path,allow_pickle=False) as old:
            if set(old.files)!=set(fields) or any(not np.array_equal(old[k],v) for k,v in fields.items()):
                raise ValueError('Existing deterministic census changed')
    coverage={v:{'current_B_original_NC_or_TTC_fails':int(failed[:,k].sum()),
                 'has_original_eligible_improving_action':int(candidates[:,k].sum()),
                 'has_original_retained_top8_improving_action':int(retained[:,k].sum()),
                 'recordings_with_any_original_eligible_alternative':len(set(recordings[candidates[:,k]])),
                 'original_learned_high_score_slot_fails':int(original_learned_winner_fails[:,k].sum())}
              for k,v in enumerate(ARMS)}
    final={'arm_coverage':coverage,'scenes':int(known.sum()),'recordings':len(set(recordings[known])),
           'explicit_same_three_BC_inference':int(accepted.sum()),'sampling':shares,
           'natural_total':int(natural_sample.sum()),'stratified_total':int(enriched_sample.sum()),
           'unique_replay_scenes':int((natural_sample|enriched_sample).sum()),
           'recording_roles':{'fit':roster[:65].tolist(),'held':roster[65:].tolist()},
           'npz':bind(path),'study':bind(ROOT/'frozen.json')}
    unchanged(output/'census.json',final)
    print({k:v for k,v in final.items() if k!='recording_roles'},flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('prepare','scan'))
    cli.add_argument('--smoke',action='store_true')
    a=cli.parse_args()
    if a.phase=='prepare':
        prepare()
    else:
        scan(a.smoke)
