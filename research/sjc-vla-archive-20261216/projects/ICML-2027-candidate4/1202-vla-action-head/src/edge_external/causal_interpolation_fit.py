"""Train matched bounded alpha, recorded-alpha, and within-source permutation controls."""

import argparse
from pathlib import Path

import numpy as np
import torch

from causal_interpolation_actor import BC, TASK, BoundedAlpha, ORIGINAL_ALPHA, blend
from causal_interpolation_audit import GRID, OUT, PLAN, SOURCE_LOCK, digest, interval, load, read, verify, write

ARMS=('teacher','recorded','permuted-teacher')
SEEDS=(271860,271861,271862)
FITUP=OUT/'fit-registered.json'
MODEL=OUT/'learned'
BATCH=256
EPOCHS=10
LR=.001


def register():
    if FITUP.is_file():
        return
    registration={'plan':digest(PLAN),'static_actor':digest(BC),'source_labels':digest(SOURCE_LOCK),
                  'width':32,'architecture':'Linear → GELU → Linear → sigmoid × 2/3',
                  'controls':list(ARMS),'seeds':list(SEEDS),'epochs':EPOCHS,'batch':BATCH,'learning_rate':LR,
                  'initial_alpha':ORIGINAL_ALPHA,'labels':'fit separable min on teacher/recorded or shuffled teacher within source type',
                  'same_weight': 'fit-only median-normalized mean endpoint-family magnitude clipped 0.15–2.5',
                  'nomination':'Run native scoring only if held original recordings favor teacher vs source-optimal fixed alpha, recorded and shuffled heads with 95% paired evidence. Test the sole fixed three-seed teacher mean.'}
    write(FITUP,registration)


def target_arrays(data,train,seed):
    a=GRID[data['teacher_best'][train]].copy()
    b=GRID[data['recorded_best'][train]]
    rng=np.random.default_rng(np.random.SeedSequence([seed,5771]))
    cells=data['domains'][train]
    c=a.copy()
    for source in np.unique(cells):
        ids=np.flatnonzero(cells==source)
        c[ids]=a[rng.permutation(ids)]
    return {'teacher':a,'recorded':b,'permuted-teacher':c}


def fit(data):
    torch.set_num_threads(4)
    train=np.flatnonzero(~data['holdout'])
    x=data['features'][train]
    center=np.mean(x,axis=0,dtype=np.float64).astype(np.float32)
    scale=np.maximum(np.std(x,axis=0,dtype=np.float64),1e-3).astype(np.float32)
    weight_index=x.shape[1]-2
    span=x[:,weight_index]
    weight=np.clip(span/max(np.median(span),1e-5),.15,2.5).astype(np.float32)
    learn=torch.from_numpy((x-center)/scale)
    ref=torch.from_numpy(weight)
    checkpoints={}
    for seed in SEEDS:
        targets=target_arrays(data,train,seed)
        order=np.random.default_rng(np.random.SeedSequence([seed,1921]))
        batches=[order.permutation(len(train)) for _ in range(EPOCHS)]
        for arm,label in targets.items():
            folder=MODEL/arm/str(seed)
            folder.mkdir(exist_ok=True,parents=True)
            torch.manual_seed(seed)
            head=BoundedAlpha(x.shape[1])
            opt=torch.optim.AdamW(head.parameters(),lr=LR,weight_decay=.01)
            score=torch.from_numpy(label)
            recent=[]
            for step in batches:
                for lo in range(0,len(step),BATCH):
                    ids=step[lo:lo+BATCH]
                    opt.zero_grad(set_to_none=True)
                    loss=(ref[ids]*(head(learn[ids])-score[ids]).square()).mean()
                    loss.backward()
                    opt.step()
                    recent.append(float(loss.detach()))
            file=folder/'weights.pt'
            temp=file.with_suffix('.pending.pt')
            torch.save({'model':head.state_dict(),'feature_center':torch.from_numpy(center),'feature_scale':torch.from_numpy(scale)},temp)
            temp.replace(file)
            checkpoints.setdefault(arm,{})[str(seed)]={'path':str(file.relative_to(TASK)),'sha256':digest(file),
                'updates':len(recent),'last_20_mean_loss':float(np.mean(recent[-20:]))}
    write(MODEL/'complete.json',{'fit_registered':digest(FITUP),'source_feasibility':digest(OUT/'source-feasibility.json'),
            'unique_train_rows_per_seed':len(train),'run_identical_population_and_order':True,'policy_checkpoints':checkpoints})


@torch.inference_mode()
def evaluate(d):
    from causal_interpolation_actor import TASK
    from bc_modes_actor import distance

    meta=read(MODEL/'complete.json')
    src=read(OUT/'source-feasibility.json')
    teacher_const=src['fit_best_constants']['teacher']
    recorded_const=src['fit_best_constants']['recorded']
    parts=d['holdout']
    group=d['recordings'][parts]
    endpoints=(d['hard'][parts],d['direct'][parts])
    care=d['teacher'][parts],d['recorded'][parts]
    source={
        'initial_one_third':np.full(len(group),ORIGINAL_ALPHA,np.float32),
        'source_teacher_constant':np.full(len(group),teacher_const,np.float32),
        'source_recorded_constant':np.full(len(group),recorded_const,np.float32),
    }
    for arm,seeds in meta['policy_checkpoints'].items():
        pair=[]
        for seed,value in seeds.items():
            model_file=TASK/value['path']
            verify(model_file,value['sha256'])
            packed=torch.load(model_file,map_location='cpu',weights_only=True)
            width=len(packed['feature_center'])
            model=BoundedAlpha(width).eval()
            model.load_state_dict(packed['model'],strict=True)
            features=(torch.from_numpy(d['features'][parts])-packed['feature_center'])/packed['feature_scale']
            candidate=model(features).numpy()
            source[f'{arm}-{seed}']=candidate
            pair.append(candidate)
        source[arm]=np.stack(pair).mean(0).astype(np.float32)
    paths={name:blend(*endpoints,a) for name,a in source.items()}
    measure={name:{target:distance(action,y) for target,y in zip(('teacher','recorded'),care,strict=True)}
             for name,action in paths.items()}
    claims={}
    for target in ('teacher','recorded'):
        assignment={}
        for name in ('initial_one_third',f'source_{target}_constant','recorded','teacher','permuted-teacher',*[f'teacher-{seed}' for seed in SEEDS]):
            if name==target:
                continue
            gap=measure[target][target]-measure[name][target]
            assignment[name]={'against_best_label':interval(gap,group)}
        claims[target]=assignment
    seed_delta={str(seed):float((measure[f'teacher-{seed}']['teacher']-measure['source_teacher_constant']['teacher']).mean()) for seed in SEEDS}
    gates={'teacher_vs_fitted_best_constant':claims['teacher']['source_teacher_constant']['against_best_label'],
           'teacher_vs_recorded':claims['teacher']['recorded']['against_best_label'],
           'teacher_vs_shuffled':claims['teacher']['permuted-teacher']['against_best_label']}
    ok=all(result['ci95'][1]<0 for result in gates.values()) and max(seed_delta.values())<0
    prediction_shift=np.linalg.norm((paths['teacher']-paths['initial_one_third'])[...,:2],axis=-1).max(1)
    artifact=OUT/'bounded-fit-held-result.json'
    write(artifact,{'fit_receipt':digest(MODEL/'complete.json'),'actual_held_source_pairs':len(group),
          'recordings':len(set(group)),'gate':{'pass':ok,'frozen_controls':gates,'individual_teacher_seed_deltas':seed_delta},
          'alpha_quantiles':{k:np.quantile(a,[0,.25,.5,.75,1]).tolist() for k,a in source.items()},
          'same_actual_plan_average_distance':{k:{m:float(y.mean()) for m,y in v.items()} for k,v in measure.items()},
          'teacher_change_vs_initial_GT_05m':int((prediction_shift>.05).sum()),'contrasts':claims})
    print(ok,gates,seed_delta,flush=True)


def run():
    register()
    d=load()
    proof=read(OUT/'source-feasibility.json')
    gap=proof['by_original_recording_split']['teacher']['held']['all']['oracle_minus_matching_best_fit_constant']
    if gap['ci95'][1]>=0.:
        write(OUT/'bounded-fit-held-result.json',{'gate':{'pass':False},'reason':'No independent physical envelope relative to source-fit constant'})
        return
    fit(d)
    evaluate(d)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('register','run'))
    {'register':register,'run':run}[parser.parse_args().action]()
