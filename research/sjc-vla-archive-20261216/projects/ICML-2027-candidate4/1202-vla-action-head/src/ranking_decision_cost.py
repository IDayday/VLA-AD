"""Profile ranking fit at each already-scored command in the original TRAIN64 panels."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np
import torch
from scipy import __version__ as scipy_version

from adaptive_metric import clustered, linear, repair_weights, solve as continuous_solve
from adaptive_metric_data import MENU, PROTOCOLS, box, coefficients, edges, load_design
from adaptive_metric_math import DIMS, RANGES, PROOF_TOL, ROUNDING_GUARD, grouped_minimum
from features_data import TASK
from features_pack import sha
from level_loss import level_objective

PREVIOUS = TASK / 'runtime/adaptive_metric_full'
MODES = ('fixed','group3','diag32')
NATIVE = tuple(PROTOCOLS)
MATERIAL_LOSSES = ('all_edge_softplus','all_edge_hinge','all_edge_rate','material_hard16_softplus','material_hard16_regression')
REGISTERED_LOSSES = ('hard_hinge','hard_regression','top_pairs','single_level','single_level_train_band','winner_level','levels','rank_levels','all_high',
                     'soft_set','soft_reward','structured')
LOSSES = MATERIAL_LOSSES + REGISTERED_LOSSES
NEAR = (0., PROOF_TOL, .001, .01)
REWARD_EPS = 1e-9
SOFT_EPS = 1e-7
HIGH_BAND = .05
MARGIN = .25
PAIR_SEED = 270846
SPEED_CEILING = 38.


def local(path):
    p=Path(path).resolve()
    for name in ('runtime','records'):
        root=TASK/name
        if p!=root and p.is_relative_to(root) and p.relative_to(root).parts[0].startswith(('ranking_decision','ranking-decision')):
            return p
    raise ValueError('Use runtime/ranking_decision* or records/ranking-decision*')


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, payload):
    with Path(path).open('x') as handle:
        json.dump(payload,handle,indent=2,sort_keys=True,allow_nan=False); handle.write('\n')


def independent_replay(points, center, l, r, groups, w, support, multipliers):
    """Bounds from original squared distances and a feasible mixture of edges, with no solver outputs."""
    long=np.longdouble; points=np.asarray(points,dtype=long); center=np.asarray(center,dtype=long)
    counts=np.bincount(groups); weights=np.asarray(w,dtype=long)
    limits=RANGES['fixed'] if len(counts)==1 else RANGES['quarter_quad']
    lo,hi=limits
    if np.any(weights<lo) or np.any(weights>hi) or abs(counts@weights-32)>1e-10:
        raise ValueError('Infeasible primal weights')
    if not len(l):
        if len(support): raise ValueError('Empty edge set has a nonempty proof')
        return 0.,0.
    norm=np.sqrt(((points[l]-points[r])**2).sum(1))
    dist=.5*((center-points)**2)@weights[groups]
    upper=float(np.max((dist[l]-dist[r])/norm))
    lam=np.asarray(multipliers,dtype=long)
    if np.any(lam<0) or not np.isfinite(lam).all() or abs(lam.sum()-1)>1e-10 or len(lam)!=len(support):
        raise ValueError('Invalid dual edge-simplex point')
    lam/=lam.sum()
    a,b=l[support],r[support]
    edge_strength=((center-points[a])**2-(center-points[b])**2)/(2*norm[support,None])
    dual=lam@edge_strength
    group_cost=np.asarray([dual[groups==k].sum() for k in range(len(counts))],dtype=long)
    lower,_=grouped_minimum(group_cost,counts,lo,hi)
    return lower,upper


def profiled_lp(c, counts):
    """Solve a reduced edge set and add violated constraints until the full certificate closes."""
    n,g=c.shape
    bounds=RANGES['quarter_quad']
    first=min(n, 12 if g<=3 else 24)
    all_edges=np.arange(n)
    score=c.sum(1)
    picked=np.argsort(-score,kind='stable')[:first]
    for attempt in range(1,10):
        if attempt==9:
            picked=all_edges
        design=np.column_stack((c[picked],-np.ones(len(picked))))
        fit=linear(np.r_[np.zeros(g),1.],A_ub=design,b_ub=np.zeros(len(picked)),
                   A_eq=np.r_[counts,0.][None],b_eq=[32.],bounds=[bounds]*g+[(None,None)])
        w=repair_weights(fit.x[:-1],counts,bounds)
        raw=-fit.ineqlin.marginals
        if raw.min() < -1e-9 or raw.sum()<=0:
            raise ArithmeticError('LP produced no feasible edge mixture')
        positive=raw>0; support=picked[positive]; lam=raw[positive]; lam/=lam.sum()
        lower,_=grouped_minimum(lam@c[support],counts,*bounds)
        trial=c@w
        if trial.max()-lower<=2e-7 or len(picked)==n:
            return w,support,lam,float(fit.fun),attempt,len(picked)
        untouched=np.ones(n,bool); untouched[picked]=False
        add=all_edges[untouched & (trial>lower+2e-7)]
        strongest=add[np.argsort(-trial[add],kind='stable')[:max(8,g)]]
        if not len(strongest):
            # A partial matrix is not certified until the independent full replay agrees.
            picked=all_edges
        else:
            picked=np.r_[picked,strongest]
    raise ArithmeticError('Unclosed candidate LP')


def finite_profile(points,l,r,mode):
    groups=DIMS[mode]; counts=np.bincount(groups); n=len(points); k=len(counts)
    if not len(l):
        return np.zeros((n,2)),np.zeros((n,2)),np.ones((n,k)),[(np.array([],int),np.array([],float)) for _ in points],np.zeros((n,3))
    holder=[]; witnesses=[]; intervals=[]; signed=[]; steps=[]
    h,m=coefficients(points,l,r)
    mapping=np.eye(k)[groups]
    for p in points:
        c=(m-h*p) if mode=='diag32' else (m-h*p)@mapping
        if mode=='fixed':
            largest=int(np.argmax(c[:,0])); w=np.ones(1); so=np.asarray([largest]); lam=np.ones(1)
            lp=float(c[largest,0]); iterations=0; active_edges=len(l)
        else:
            w,so,lam,lp,iterations,active_edges=profiled_lp(c,counts)
        low,high=independent_replay(points,p,l,r,groups,w,so,lam)
        if high-low>3e-6 or high<low-ROUNDING_GUARD or max(abs(low-lp),abs(high-lp))>3e-6:
            raise ArithmeticError(f'Uncertified candidate objective for {mode}: {low}, {lp}, {high}')
        intervals.append([max(0.,low-ROUNDING_GUARD),max(0.,high+ROUNDING_GUARD)])
        signed.append([low,high]); holder.append(w); witnesses.append((so,lam)); steps.append([lp,iterations,active_edges])
    return np.asarray(intervals),np.asarray(signed),np.asarray(holder),witnesses,np.asarray(steps)


def quantile(values):
    x=np.asarray(values,float); x=x[np.isfinite(x)]
    return {'n':len(x),'mean':float(x.mean()) if len(x) else None,
            'quantiles_0_25_50_75_90_95_99_100':np.quantile(x,[0,.25,.5,.75,.9,.95,.99,1]).tolist() if len(x) else None}


def bound_gap(bounds, rewards):
    qmax=float(max(rewards)); good=rewards>=qmax-HIGH_BAND-REWARD_EPS
    winner=rewards>=qmax-REWARD_EPS
    glo,ghi=bounds.min(0); hlo,hhi=bounds[good].min(0)
    lower,upper=max(0.,hlo-ghi),max(0.,hhi-glo)
    if lower>upper+ROUNDING_GUARD:
        raise ArithmeticError('Invalid nested optimum interval')
    records={}
    for delta in NEAR:
        possible=bounds[:,0]<=ghi+delta
        guaranteed=bounds[:,1]<=glo+delta
        # A candidate whose upper bound precedes all competing lower bounds is certainly the unique minimizer.
        index=int(np.argmin(bounds[:,1]))
        if bounds[index,1] < np.min(np.delete(bounds[:,0],index)):
            guaranteed[index]=True
        num=0.5*bounds.sum(axis=1)
        tied=num<=num.min()+max(delta,ROUNDING_GUARD*2)
        lo_possible=np.min(rewards[possible]); hi_possible=np.max(rewards[possible]); sure=rewards[guaranteed]
        records[str(delta)]={'possible':int(possible.sum()),'guaranteed':int(guaranteed.sum()),
            'possible_high':int((possible&good).sum()),'guaranteed_high':int((guaranteed&good).sum()),
            'possible_winner':int((possible&winner).sum()),'guaranteed_winner':int((guaranteed&winner).sum()),
            'numerically_tied':int(tied.sum()),'numerical_best_regret':float(qmax-rewards[tied].max()),
            'numerical_worst_regret':float(qmax-rewards[tied].min()),
            'best_regret_lower':float(qmax-hi_possible),
            'best_regret_upper':float(qmax-(sure.max() if len(sure) else lo_possible)),
            'worst_regret_lower':float(qmax-(sure.min() if len(sure) else hi_possible)),
            'worst_regret_upper':float(qmax-lo_possible)}
    return {'opt_lower':float(glo),'opt_upper':float(ghi),'high_opt_lower':float(hlo),'high_opt_upper':float(hhi),
            'gap_lower':float(lower),'gap_upper':float(upper),'strict_high_excluded':bool(lower>PROOF_TOL),
            'high_compatible_at_tolerance':bool(upper<=PROOF_TOL),'numerically_unresolved':bool(lower<=PROOF_TOL<upper),
            'reward_max':qmax,'perfect_score_candidates':int((rewards>=1-REWARD_EPS).sum()),'high_candidates':int(good.sum()),
            'global_winners':int(winner.sum()),'global_winner_f_zero_within_tol':int((winner&(bounds[:,1]<=PROOF_TOL)).sum()),
            'exact_zero_centers':int((bounds[:,1]==0).sum()),'tie_and_near_opt':records}


def signed_deficits(points,center,l,r):
    if not len(l):
        return np.array([],float)
    dist=.5*((points-center)**2).sum(1)
    norm=np.linalg.norm(points[l]-points[r],axis=1)
    return (dist[l]-dist[r])/norm


def smooth_oracles(points,poses,reward,l,r):
    distances=.5*((points[:,None,:]-points[None,:,:])**2).sum(-1)
    gap=reward[l]-reward[r]
    if len(l):
        norm=np.linalg.norm(points[l]-points[r],axis=1)
        f=(distances[:,l]-distances[:,r])/norm
        a=(gap*np.logaddexp(0,f/MARGIN)/math.log(2)).mean(1)
        b=(gap*np.maximum(f,0)).mean(1)
        c=(f>PROOF_TOL).mean(1)
        geom=norm.clip(min=.03)
        hard=np.argsort(-gap/(geom+.22),kind='stable')[:16]
        signed=(distances[:,l[hard]]-distances[:,r[hard]])/geom[hard]
        d=(gap[hard]*np.logaddexp(0,signed/MARGIN)/math.log(2)).mean(1)
        error=np.abs(-signed-.75*gap[hard]); reg=np.where(error<.25,.5*error**2/.25,error-.125)
        logits=-signed/(.75*.15); prob=1/(1+np.exp(-gap[hard]/.15))
        e=(reg+.25*(np.logaddexp(0,logits)-prob*logits)).mean(1)
    else:
        a=b=c=d=e=np.zeros(len(points))
    losses=[a,b,c,d,e]
    with torch.inference_mode():
        targets=torch.from_numpy(np.asarray(poses,dtype=np.float32))
        banks=targets[None]
        q=torch.from_numpy(np.asarray(reward,dtype=np.float32))[None]
        # The registered implementation returns a batch mean. Vectorize its singleton scene calls.
        for mode in REGISTERED_LOSSES:
            registered='single_level' if mode=='single_level_train_band' else mode
            band=.1 if mode=='single_level_train_band' else HIGH_BAND
            fn=lambda plan: level_objective(plan[None],banks,q,registered,margin=MARGIN,top_band=band)[0]
            losses.append(torch.vmap(fn)(targets).numpy().astype(float))
    return np.stack(losses)


def proxy_results(losses,q):
    output={}; qmax=q.max()
    for name,x in zip(LOSSES,losses,strict=True):
        minx=x.min(); exact=x<=minx+SOFT_EPS; near=x<=minx+.01
        output[name]={'minimum':float(minx),'exact_ties':int(exact.sum()),'near_ties_at_001':int(near.sum()),
                      'exact_best_regret':float(qmax-q[exact].max()),'exact_worst_regret':float(qmax-q[exact].min()),
                      'near_best_regret':float(qmax-q[near].max()),'near_worst_regret':float(qmax-q[near].min()),
                      'all_exact_outside_high':bool(q[exact].max()<qmax-HIGH_BAND-REWARD_EPS)}
    return output


def continuous_reference(jobs,design):
    summary=read(PREVIOUS/'summary.json'); proof=read(PREVIOUS/'verified.json')
    if proof['status']!='PASS_INDEPENDENT_LEGACY_PHI_NATIVE_CERTIFICATE_REPLAY' or proof['summary_sha256']!=sha(PREVIOUS/'summary.json'):
        raise ValueError('Require the independent continuous-box reference proof')
    if summary['sources_sha256']!=design['sources_sha256']:
        raise ValueError('Continuous and decision experiment refer to different TRAIN data')
    if summary['files']['per-scene.jsonl']!=sha(PREVIOUS/'per-scene.jsonl'):
        raise ValueError('Previously verified continuous optima have changed')
    expected={job['row'] for job in jobs}; result={}
    with (PREVIOUS/'per-scene.jsonl').open() as handle:
        for line in handle:
            r= json.loads(line)
            if r['row'] not in expected or r['K']!=64 or r['range'] not in ('fixed','quarter_quad'):
                continue
            key=(r['row'],r['version'],r['mode'])
            if key in result:
                raise ValueError('Duplicate continuous reference for a frozen scenario')
            result[key]=r
    if len(result)!=len(expected)*len(NATIVE)*len(MODES):
        raise ValueError('Incomplete continuous reference coverage')
    return result,{'summary_sha256':sha(PREVIOUS/'summary.json'),'verified_sha256':sha(PREVIOUS/'verified.json'),
                   'per_scene_sha256':sha(PREVIOUS/'per-scene.jsonl')}


def choose_pairs(jobs,count):
    groups=defaultdict(list)
    for job in jobs: groups[job['pair_id']].append(job['session'])
    if any(len(value)!=2 for value in groups.values()) or not 0<=count<=len(groups):
        raise ValueError('Subset must consist of complete pairs')
    sessions=sorted({s for v in groups.values() for s in v})
    lookup={s:i for i,s in enumerate(sessions)}
    pair=np.asarray(sorted(groups)); cov=np.asarray([[lookup[s] for s in groups[p]] for p in pair])
    totals=np.bincount(cov.ravel(),minlength=len(sessions)); observed=np.zeros(len(sessions)); chosen=np.zeros(len(pair),bool)
    rng=np.random.default_rng(PAIR_SEED); order=rng.permutation(len(pair)); ratio=count/len(pair)
    # Deterministic proportional allocation to both endpoints' recording strata.
    for _ in range(count):
        deficit=(totals*ratio-observed)/np.sqrt(totals)
        benefit=deficit[cov].sum(1)+2*(observed[cov]==0).sum(1)
        benefit[chosen]=-np.inf
        k=order[np.argmax(benefit[order])]; chosen[k]=True
        np.add.at(observed,cov[k],1)
    return set(pair[chosen].tolist()),dict(zip(sessions,observed.astype(int).tolist(),strict=True))


def compute(payload):
    job,bank,adaptive,baseline=payload
    start=monotonic(); points=job['points']; poses=bank[job['ids']]
    if len(set(job['ids']))!=64 or not np.isfinite(points).all():
        raise ValueError('Unexpected TRAIN64 candidate identity')
    lo,hi=box(); in_box=((points>=lo-1e-9)&(points<=hi+1e-9)).all(1); gt=job['gt']
    gt_inside=bool(((gt>=lo)&(gt<=hi)).all())
    ideal=-((points-gt)**2).sum(1); excursion=np.ptp(ideal)
    qideal=(ideal-ideal.min())/max(excursion,1e-10)
    a,b,_=edges(points,qideal); derived=signed_deficits(points,gt,a,b)
    if len(derived) and np.max(derived)>PROOF_TOL:
        raise ArithmeticError('Known geometry-derived order excludes the generating GT point')
    out=[]
    for version in NATIVE:
        q=job['scores'][version].astype(float); l,r,degenerate=edges(points,q)
        if len(l)!=job['old'][version,64][0]:
            raise ValueError('Changed material preference edge count')
        best=np.argmax(q); top_l,top_r,_=edges(points,q,winner=True)
        if np.max(signed_deficits(points,points[best],top_l,top_r),initial=0.)>1e-10:
            raise ArithmeticError('Global winner should satisfy its own winner-only preferences')
        losses=smooth_oracles(points,poses,q,l,r)
        for mode in (MODES if adaptive else MODES[:1]):
            bounds,signed,w,support,iterations=finite_profile(points,l,r,mode)
            old=baseline[version,mode]; contour=bound_gap(bounds,q)
            if old['token']!=job['token'] or old['session']!=job['session'] or old['edges']!=len(l):
                raise ValueError('Continuous reference is not the same scene and edge set')
            prior_lower=max(0.,(old['closed_lower'] or 0.)-ROUNDING_GUARD)
            prior_upper=max(0.,old['replayed_upper']+ROUNDING_GUARD) if len(l) else 0.
            if in_box.any() and np.min(bounds[in_box,1])+PROOF_TOL<prior_lower:
                raise ArithmeticError('Finite center beats an independently valid continuous-box lower bound')
            out.append(({'row':job['row'],'version':version,'mode':mode,'session':job['session'],'pair_id':job['pair_id'],
                'token':job['token'],'edges':len(l),'degenerate_edges_removed':degenerate,'old_fixed_certified':job['old'][version,64][2],
                'old_fixed_slack':job['old'][version,64][1],'prior_continuous_certified':old['certified'],
                'prior_continuous_lower':prior_lower,'prior_continuous_upper':prior_upper,'out_of_box_centers':int((~in_box).sum()),
                'expert_in_box':gt_inside,'expert_real_edge_max_positive_fixed':max(0.,float(np.max(signed_deficits(points,gt,l,r),initial=0.))),
                'expert_generated_edge_count':len(derived),'expert_generated_max_positive':max(0.,float(np.max(derived,initial=0.))),
                'winner_only_perfect_at_self':True,'max_primal_dual_width':float(np.max(bounds[:,1]-bounds[:,0])),
                'max_signed_primal_dual_width':float(np.max(signed[:,1]-signed[:,0])),
                'max_signed_opt_error':float(np.max(np.abs(signed-iterations[:,:1]))),
                'max_lp_iterations':int(np.max(iterations[:,1])),**contour},bounds,signed,w,support,iterations,losses,q,l,r))
        modes=[entry for entry in out if entry[0]['version']==version]
        for a,b in zip(modes,modes[1:]):
            if np.any(b[1][:,0]>a[1][:,1]+PROOF_TOL):
                raise ArithmeticError('Adaptive feasible weights fail to contain the smaller family')
        if adaptive:
            for entry in modes[1:]:
                wpoint=entry[3][:,DIMS[entry[0]['mode']]]
                d=.5*np.einsum('ijd,id->ij',(points[:,None]-points[None])**2,wpoint)
                if len(l):
                    c=(d[:,l]-d[:,r])/np.linalg.norm(points[l]-points[r],axis=1)
                    entry[0]['gap_softplus_at_profile_w']=((q[l]-q[r])*np.logaddexp(0,c/MARGIN)/math.log(2)).mean(1).tolist()
        for entry in modes:
            entry[0]['worker_scene_s']=(monotonic()-start)
            if entry[0]['mode']=='fixed': entry[0]['finite_surrogate_oracles']=proxy_results(losses,q)
    return out,monotonic()-start


def meta_stats(rows):
    if not rows:
        return {'scenes':0}
    common=np.ones(len(rows)); sessions=np.asarray([r['session'] for r in rows])
    strict=np.asarray([r['strict_high_excluded'] for r in rows]); good=np.asarray([r['high_compatible_at_tolerance'] for r in rows]);
    rec={'scenes':len(rows),'pairs':len({r['pair_id'] for r in rows}),'sessions':len(set(sessions)),
         'has_edges_n':int(sum(r['edges']>0 for r in rows)),'strict_high_excluded':clustered(strict,common,sessions),
         'high_compatible_at_tolerance':clustered(good,common,sessions),'unresolved_n':int(sum(r['numerically_unresolved'] for r in rows)),
         'strict_high_excluded_clustered_by_pair':clustered(strict,common,np.asarray([r['pair_id'] for r in rows])),
         'scenes_with_perfect_score':int(sum(r['perfect_score_candidates']>0 for r in rows)),
         'scenes_with_global_winner_f_zero_within_tol':int(sum(r['global_winner_f_zero_within_tol']>0 for r in rows)),
         'scenes_with_no_zero_center':int(sum(r['exact_zero_centers']==0 for r in rows)),
         'scenes_with_expert_outside_wide_box':int(sum(not r['expert_in_box'] for r in rows)),
         'out_of_box_candidate_count':int(sum(r['out_of_box_centers'] for r in rows)),
         'positive_control_generated_edge_scenes':int(sum(r['expert_generated_edge_count']>0 for r in rows)),
         'positive_control_expert_max_violation':max(r['expert_generated_max_positive'] for r in rows),
         'max_primal_dual_width':max(r['max_primal_dual_width'] for r in rows),
         'max_signed_primal_dual_width':max(r['max_signed_primal_dual_width'] for r in rows),
         'max_signed_opt_error':max(r['max_signed_opt_error'] for r in rows),
         'max_lp_iterations':max(r['max_lp_iterations'] for r in rows),
         'gap_lower':quantile([r['gap_lower'] for r in rows]),'gap_upper':quantile([r['gap_upper'] for r in rows]),
         'candidate_min_positive_violation_lower':quantile([r['opt_lower'] for r in rows]),
         'optimal_centers_positive_even_if_continuous_feasible':sum(r['opt_lower']>PROOF_TOL and r['prior_continuous_upper']<=PROOF_TOL for r in rows),
         'real_edges_expert_violation_at_fixed_weights':quantile([r['expert_real_edge_max_positive_fixed'] for r in rows])}
    rec['tie_and_near_opt']={}
    for delta in NEAR:
        selection=[r['tie_and_near_opt'][str(delta)] for r in rows]
        rec['tie_and_near_opt'][str(delta)]={
            'fields':{key:quantile([r[key] for r in selection]) for key in selection[0]},
            'any_high_possibly_optimal':int(sum(r['possible_high']>0 for r in selection)),
            'any_high_certainly_optimal':int(sum(r['guaranteed_high']>0 for r in selection)),
            'any_global_winner_possibly_optimal':int(sum(r['possible_winner']>0 for r in selection)),
            'any_global_winner_certainly_optimal':int(sum(r['guaranteed_winner']>0 for r in selection)),
            'all_candidates_in_tie_could_lose_more_than_005':int(sum(r['best_regret_lower']>HIGH_BAND+REWARD_EPS for r in selection)),
            'regret_at_least_005_possible_under_some_tie':int(sum(r['worst_regret_upper']>HIGH_BAND+REWARD_EPS for r in selection))}
    if 'finite_surrogate_oracles' in rows[0]:
        rec['finite_surrogate_oracles']={name:{
            'higher_than_005_best_tie_regret':int(sum(r['finite_surrogate_oracles'][name]['all_exact_outside_high'] for r in rows)),
            **{field:quantile([r['finite_surrogate_oracles'][name][field] for r in rows])
               for field in ('exact_best_regret','exact_worst_regret','near_best_regret','near_worst_regret','exact_ties')}
            } for name in LOSSES}
    return rec


def pair_statistics(rows,modes,keep):
    records={mode:{row['row']:row for row in rows if row['mode']==mode and row['row'] in keep} for mode in modes}
    result={}
    for x,y in zip(modes,modes[1:]):
        left,right=records[x],records[y]
        eligible=left.keys()&right.keys()
        if not eligible:
            continue
        table=Counter((('excluded' if left[i]['strict_high_excluded'] else 'compatible' if left[i]['high_compatible_at_tolerance'] else 'unresolved'),
                       ('excluded' if right[i]['strict_high_excluded'] else 'compatible' if right[i]['high_compatible_at_tolerance'] else 'unresolved'))
                      for i in eligible)
        result[f'{x}_to_{y}']={'paired_scenes':len(eligible),'status_transitions':{f'{a}_to_{b}':n for (a,b),n in table.items()},
            'change_in_descriptive_regret_best_exact_tie':quantile([right[i]['tie_and_near_opt']['0.0']['numerical_best_regret']-
                left[i]['tie_and_near_opt']['0.0']['numerical_best_regret'] for i in eligible])}
    return result


def summary(rows, adaptive_rows, registered_rows):
    result={}
    for version in NATIVE:
        result[version]={}
        version_rows=[row for row in rows if row['version']==version]
        for mode in (*MODES,'fixed_on_adaptive_subset',*(f'{m}_on_registered_adaptive_subset' for m in MODES)):
            base=mode.split('_on_')[0]
            subset=adaptive_rows if mode=='fixed_on_adaptive_subset' else registered_rows if '_on_registered_' in mode else None
            select=[row for row in version_rows if row['mode']==base and (subset is None or row['row'] in subset)]
            if not select: continue
            grouped={}
            for label, group in [('all',select),('old_fixed_certified',[r for r in select if r['old_fixed_certified']]),
                                 ('old_fixed_other',[r for r in select if not r['old_fixed_certified']])]:
                grouped[label]=meta_stats(group)
            sessions=defaultdict(list)
            for row in select: sessions[row['session']].append(row)
            by_session={key:{'scenes':len(bucket),'strict_high_excluded':sum(row['strict_high_excluded'] for row in bucket),
                             'compatible':sum(row['high_compatible_at_tolerance'] for row in bucket),
                             'unresolved':sum(row['numerically_unresolved'] for row in bucket),
                             'real_reward_regret_at_exact_lower_mean':float(np.mean([row['tie_and_near_opt']['0.0']['best_regret_lower'] for row in bucket])),
                             'real_reward_regret_at_exact_upper_mean':float(np.mean([row['tie_and_near_opt']['0.0']['best_regret_upper'] for row in bucket]))}
                        for key,bucket in sorted(sessions.items())}
            result[version][mode]={'groups':grouped,'recordings':by_session}
        result[version]['paired_weight_family_transitions']=pair_statistics(version_rows,MODES,adaptive_rows)
        result[version]['registered_subset_paired_weight_family_transitions']=pair_statistics(version_rows,MODES,registered_rows)
    return result


def pack(out, results, jobs, adaptive_rows, registered_rows, metadata, worker_time):
    rec=[]; bounds=[]; signed=[]; weights=[]; losses=[]; iterations=[]; rewards=[]; offsets=[0]; pref=[]; other=[]; dual=[]
    by_idx={job['row']:job for job in jobs}
    for values in results:
        for row,bd,sd,w,sup,step,loss,q,l,r in values:
            rec.append(row); bounds.append(bd); signed.append(sd); iterations.append(step); losses.append(loss); rewards.append(q)
            weights.append(np.pad(w,((0,0),(0,32-w.shape[1])),constant_values=np.nan))
            for cells,mass in sup:
                pref.extend(l[cells]); other.extend(r[cells]); dual.extend(mass)
                offsets.append(len(pref))
    row_id=np.asarray([r['row'] for r in rec]); versions=np.asarray([r['version'] for r in rec]); mode=np.asarray([r['mode'] for r in rec]);
    ids=np.stack([by_idx[r]['ids'] for r in row_id]); points=np.stack([by_idx[r]['points'] for r in row_id]);
    with (out/'candidate-profiles.npz').open('xb') as handle:
        np.savez_compressed(handle,row=row_id,version=versions,mode=mode,ids=ids,points=points,reward=np.stack(rewards),
                            bounds=np.stack(bounds),signed=np.stack(signed),w=np.stack(weights),
                            lp_steps=np.stack(iterations),losses=np.stack(losses),loss_names=LOSSES,
                            dual_offsets=np.asarray(offsets),dual_preferred=np.asarray(pref,np.int16),
                            dual_other=np.asarray(other,np.int16),dual_lambda=np.asarray(dual,np.float64))
    with (out/'per-scene.jsonl').open('x') as handle:
        for row in rec: handle.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    outdoc={**metadata,'protocols':list(NATIVE),'modes':list(MODES),'adaptive_scenes':len(adaptive_rows),
            'registered_adaptive_scenes':len(registered_rows),'results':summary(rec,adaptive_rows,registered_rows),
            'rows':len(rec),'center_profiles':len(rec)*64,'worker_core_s':worker_time,
            'candidate_profiles_sha256':sha(out/'candidate-profiles.npz'),'per_scene_sha256':sha(out/'per-scene.jsonl')}
    write(out/'summary.json',outdoc)


def run(args):
    start=monotonic(); out=local(args.out)
    if out.exists() or not 1<=args.workers<=len(os.sched_getaffinity(0)) or args.adaptive_scenes<0 or args.adaptive_scenes%2:
        raise ValueError('Output must be fresh; CPU count and adaptive complete-pair size must be valid')
    torch.set_num_threads(1)
    jobs,design=load_design(limit_pairs=args.smoke_pairs)
    baseline,prior=continuous_reference(jobs,design)
    count=min(args.adaptive_scenes,len(jobs))//2
    prereg,registered_distribution=choose_pairs(jobs,min(count,256))
    pairs,distribution=set(prereg),dict(registered_distribution)
    if count>len(prereg):
        appended,extra_distribution=choose_pairs([j for j in jobs if j['pair_id'] not in prereg],count-len(prereg))
        pairs.update(appended)
        for key,value in extra_distribution.items(): distribution[key]+=value
    adaptive={job['row'] for job in jobs if job['pair_id'] in pairs}
    registered={job['row'] for job in jobs if job['pair_id'] in prereg}
    with np.load(MENU/'BANK.npz',allow_pickle=False) as source:
        bank=source['poses']
    with np.load(MENU/'TRAIN.npz',allow_pickle=False) as menu:
        for job in jobs: job['log']=str(menu['logs'][job['row']])
    jobs_iter=((job,bank,job['row'] in adaptive,{(v,m):baseline[job['row'],v,m] for v in NATIVE for m in MODES}) for job in jobs)
    picked=[]; worker=0.
    def collect(stream):
        nonlocal worker
        for n,(scene,w) in enumerate(stream,1):
            for row,*_ in scene: row['log']=jobs[n-1]['log']
            picked.append(scene); worker+=w
            if n%64==0: print(f'{n}/{len(jobs)} TRAIN scenes',flush=True)
    if args.workers==1:
        collect(map(compute,jobs_iter))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            collect(pool.map(compute,jobs_iter,chunksize=2))
    staging=out.with_name(f'{out.name}-staging-{uuid4().hex}'); staging.mkdir(parents=True)
    details=dict(population='TRAIN',status='computed_requires_independent_release_replay',smoke=args.smoke_pairs is not None,
        smoke_pairs=args.smoke_pairs,input_design=design,continuous_reference=prior,adaptive_pair_ids=sorted(pairs),adaptive_recording_counts=distribution,
        registered_adaptive_pair_ids=sorted(prereg),registered_adaptive_recording_counts=registered_distribution,
        pair_sampling_seed=PAIR_SEED,proof_gap_threshold=PROOF_TOL,rounding_guard=ROUNDING_GUARD,
        reward_high_band=HIGH_BAND,native_reward_tie_tolerance=REWARD_EPS,near_radius_in_violation_units=NEAR,
        soft_surrogate_tie_tolerance=SOFT_EPS,registered_margin=MARGIN,adaptive_bounds=RANGES['quarter_quad'],
        source_sha256={name:sha(TASK/'src'/name) for name in ('ranking_decision_cost.py','level_loss.py','adaptive_metric.py',
                                                              'adaptive_metric_math.py','adaptive_metric_data.py')},
        solver=f'SciPy {scipy_version} HiGHS, 1 thread per worker',workers=args.workers,compute_wall_s=monotonic()-start)
    pack(staging,picked,jobs,adaptive,registered,details,worker)
    staging.rename(out)
    print(f'{len(jobs)} TRAIN scenes ({len(adaptive)} adaptive), {sum(map(len,picked))*64} center profiles; {worker:.3f} CPU worker-s',flush=True)


def synthetic(args):
    from itertools import permutations
    out=local(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    p=np.zeros((5,32)); p[:,0]=[-2.,-1.,0.,.7,1.9]
    examples={}
    for order in permutations(np.linspace(0,1,5)):
        q=np.asarray(order); l,r,_=edges(p,q)
        bounds,*_=finite_profile(p,l,r,'fixed'); outcome=bound_gap(bounds,q)
        if outcome['opt_lower']>PROOF_TOL and outcome['high_compatible_at_tolerance'] and 'bad_ranking_but_good_choice' not in examples:
            continuous,_=continuous_solve(p,l,r,'fixed','fixed')
            if continuous['certified']:
                examples['bad_ranking_but_good_choice']={'q':q.tolist(),'continuous_lower':continuous['closed_lower'],**outcome}
        if outcome['strict_high_excluded']:
            examples.setdefault('strict_exclusion_of_high_choices',{'q':q.tolist(),**outcome})
        if len(examples)==2: break
    assert len(examples)==2
    qconst=np.full(5,.88); l,r,_=edges(p,qconst); f,*_=finite_profile(p,l,r,'diag32')
    assert (f==0).all() and bound_gap(f,qconst)['global_winners']==5
    rng=np.random.default_rng(270847); errors={}; full_solves=0
    for mode in ('group3','diag32'):
        width=len(np.bincount(DIMS[mode])); counts=np.bincount(DIMS[mode]); checks=[]
        for _ in range(8):
            a=rng.normal(0,1,(420,width)); w,idx,lam,s,_,_=profiled_lp(a,counts)
            fit=linear(np.r_[np.zeros(width),1.],A_ub=np.c_[a,-np.ones(len(a))],b_ub=np.zeros(len(a)),
                       A_eq=np.r_[counts,0.][None],b_eq=[32.],bounds=[RANGES['quarter_quad']]*width+[(None,None)])
            lo,_=grouped_minimum(lam@a[idx],counts,*RANGES['quarter_quad']); hi=float(np.max(a@w))
            assert lo-ROUNDING_GUARD<=fit.fun<=hi+ROUNDING_GUARD
            checks.extend([abs(fit.fun-lo),abs(fit.fun-hi),abs(fit.fun-s)]); full_solves+=1
        errors[mode]=max(checks)
    # Compare the vectorized source loss with direct singleton calls on a realized source-compatible fixture.
    poses=np.zeros((8,8,3),np.float32)
    poses[:,:,0]=np.arange(1,9)[None]*np.linspace(.2,.9,8)[:,None]
    poses[:,:,1]=rng.normal(0,.1,(8,8)); q=rng.random(8).astype(np.float32)
    from adaptive_metric_data import embed
    phi=embed(poses); l,r,_=edges(phi,q)
    loss=smooth_oracles(phi,poses,q,l,r); direct=[]
    with torch.inference_mode():
        bank=torch.from_numpy(poses)[None]; utility=torch.from_numpy(q)[None]
        for i in (0,2,7):
            expected=[float(level_objective(bank[:,i],bank,utility,'single_level' if name=='single_level_train_band' else name,
                              margin=MARGIN,top_band=.1 if name=='single_level_train_band' else HIGH_BAND)[0]) for name in REGISTERED_LOSSES]
            direct.append(float(np.max(np.abs(loss[len(MATERIAL_LOSSES):,i]-expected))))
    assert max(direct)<=1e-6
    write(out,{'status':'synthetic_pass','examples':examples,'no_edges_exact_all_ties':True,
               'independent_full_lp_checks':full_solves,'max_full_lp_error_by_mode':errors,'source_loss_max_difference':max(direct)})


def main():
    p=argparse.ArgumentParser(description=__doc__); commands=p.add_subparsers(dest='command',required=True)
    full=commands.add_parser('run'); full.add_argument('--out',type=Path,required=True); full.add_argument('--workers',type=int,default=24)
    full.add_argument('--adaptive-scenes',type=int,default=512); full.add_argument('--smoke-pairs',type=int,choices=(1,2,3,4))
    smoke=commands.add_parser('synthetic'); smoke.add_argument('--out',type=Path,required=True)
    args=p.parse_args(); {'run':run,'synthetic':synthetic}[args.command](args)


if __name__=='__main__':
    main()
