"""Replay raw-coordinate continuous ranking certificates without invoking a solver."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from time import monotonic

import numpy as np

from continuous_ranking_cell_data import (LSCALE, MODES, PROTOCOLS, TASK, TOL, clauses,
        dual_items, exact_cell, load_inputs, load_json, locked, nearest_closed,
        primal_plan, sha, shard_jobs, unpack_weights)


def lower(data,cert,j):
    e0,e1,raw,cell,gamma=dual_items(data,cert,j)
    points=data['points'].astype(np.longdouble)
    lo,hi=(np.asarray(v,dtype=np.longdouble) for v in data['box'])
    a=np.r_[e0,np.repeat(j if j is not None else 0,len(cell))]; b=np.r_[e1,cell]
    z=np.r_[raw.astype(np.longdouble)/LSCALE,gamma.astype(np.longdouble)]
    # Independently recover unnormalized coordinates from native bank slots.
    diff=points[a]-points[b]
    denom=np.sqrt(np.einsum('ed,ed->e',diff,diff))
    moment=z/denom
    h=np.einsum('e,ed->d',moment,diff)
    m=np.einsum('e,ed,ed->d',moment*.5,diff,points[a]+points[b])
    c=m-np.where(h>=0,hi,lo)*h
    groups=data['group']; counts=data['counts']
    gcost=np.stack([sum(c[groups==g]) for g in range(len(counts))])
    a,b=data['w_bounds']
    # Weight-budget dual, independent of the solver-side greedy construction.
    # For every scalar eta the following expression is a valid lower bound.
    eta=(gcost/counts)[:,None]
    residual=gcost[None,:]-eta*counts
    bound=np.max(32*eta[:,0]+np.minimum(a*residual,b*residual).sum(1))
    scale=max(np.max(abs(points)),np.max(abs(lo)),np.max(abs(hi)))
    guard=max(3e-8,2**-39*(1+len(z))*(1+np.sum(gamma,dtype=np.longdouble))*(1+scale))
    return float(max(0,bound-guard))


def upper(data,p,w):
    points=data['points'].astype(np.longdouble)
    l,r=data['e']
    if not len(l):
        return 0.
    a,b=points[l],points[r]; diff=b-a
    numerator=((2*p-a-b)*diff)@w
    denom=2*np.sqrt((diff*diff).sum(1))
    bounding=max(np.max(abs(points)),*(np.max(abs(x)) for x in data['box']))
    guard=max(3e-8,2**-36*(1+bounding))
    return float(max(0,np.max(numerator/denom)+guard))


def replay(data,record,expected):
    if record['index']!=expected:
        raise ValueError('Serialized primal/dual refer to another cell')
    eps=lower(data,record['dual'],expected)
    if not np.isclose(float(record['lower']),eps,rtol=0,atol=3e-9):
        raise ValueError(f'Dual replay mismatch for cell {expected}: stored {record["lower"]}, recalculated {eps}')
    if record['status']=='empty_certified':
        if expected is None or eps<=0 or record['primal'] is not None or record['dual']['lambda_u']:
            raise ValueError('Positive cell-only lower bound required to exclude an empty cell')
        return {'lower':np.inf,'upper':np.inf,'width':None,'kind':'empty','tie':[]}
    eps=eps-3e-10 if eps>3e-10 else 0.
    p=record['primal']
    if p is None:
        if record['upper'] is not None or record['nearest_closed_on_primal']:
            raise ValueError('An upper bound requires actual box/cell-feasible weights and point')
        return {'lower':eps,'upper':np.inf,'width':None,'kind':'no_upper','tie':[]}
    z=np.asarray(p['p']); path=data['points']; lo,hi=data['box']
    w=unpack_weights(p['w_units'],data['counts'],data['w_bounds'])
    w=w[data['group']]
    if (z.shape!=(32,) or not np.isfinite(z).all() or np.any(z<lo) or np.any(z>hi)
            or not np.array_equal(np.asarray(p['t']),w*z)
            or expected is not None and not exact_cell(path,expected,z,p['w_units'],data['group'])):
        raise ValueError(f'Upper primal cannot be certified inside closed cell {expected}')
    nearest=nearest_closed(path,z,p['w_units'],data['group'])
    if nearest!=record['nearest_closed_on_primal'] or not nearest or expected is not None and expected not in nearest:
        raise ValueError('Nearest candidates not reproducibly inside their closed cells')
    maximum=upper(data,z.astype(np.longdouble),w.astype(np.longdouble))
    if not np.isclose(maximum,float(record['upper']),rtol=0,atol=3e-9) or eps>maximum+3e-10:
        raise ValueError(f'Upper replay mismatch for cell {expected}')
    maximum+=3e-10
    return {'lower':eps,'upper':maximum,'width':maximum-eps,'kind':'bounded','tie':nearest}


def serial(v):
    return float(v) if np.isfinite(v) else None


def analyze(data,row):
    classes=clauses(data)
    full=replay(data,row['global'],None)
    edge_count=len(data['e'][0])
    if (edge_count!=row['pref_edges'] or data['removed']!=row['degenerate_pref_edges']
            or row['reward_constant']!=bool(np.ptp(data['q'])==0)
            or row['max_reward']!=float(np.max(data['q'])) or full['kind']!='bounded'
            or row['exact_duplicate_coordinate_actions']!=len(data['points'])-len(np.unique(data['points'],axis=0))):
        raise ValueError('Native edge, reward identity or global bound changed')
    nearest=set(full['tie'])
    global_tie=bool(nearest&set(classes['high']) and nearest&set(classes['low']))
    if global_tie!=row['cross_class_global_primal_tie']:
        raise ValueError('Global closed tie flag not reproducible')
    widths=[full['width']]
    decision={}
    for name,items in classes.items():
        group=row['classes'][name]
        evaluated=group['evaluated']
        used=[r['index'] for r in evaluated]; remaining=group['unevaluated_slots']
        if (group['size']!=len(items) or len(set(used+remaining))!=len(used)+len(remaining)
                or set(used+remaining)!=set(items)):
            raise ValueError('Archived cell roster does not match native return-based classes')
        if not items:
            decision[name]={'decision':'class_absent','covered_cells':0,'num_empty_cells':0,'unresolved_cells':0,
                            'has_cross_class_near_optimal_primal_tie':False,'width_max':None}
            continue
        proofs={r['index']:replay(data,r,r['index']) for r in evaluated}
        if any(r['width'] is not None for r in proofs.values()):
            widths.extend(r['width'] for r in proofs.values() if r['width'] is not None)
        certified_empty=len([r for r in proofs.values() if r['kind']=='empty'])
        seen_lower=[max(full['lower'],r['lower']) for r in proofs.values()]
        upper_bound=min([r['upper'] for r in proofs.values()] or [np.inf])
        lower_bound=min(seen_lower+[full['lower']]*bool(remaining))
        # A certified nonempty feasible cell is no worse than its best witness.
        low_gap=max(0.,lower_bound-full['upper'])
        up_gap=max(0.,upper_bound-full['lower'])
        near=[j for j,r in proofs.items() if r['upper']-full['lower']<=TOL]
        if remaining and not near:
            # Guard margins may increase the independent upper by a few machine units.
            # Treat borderline early-stops as unresolved, never as certified.
            stopped_at_border=any(r['upper'] is not None and r['upper']-row['global']['lower']<=TOL for r in evaluated)
            if not stopped_at_border:
                raise ValueError('A class was stopped without its numerical compatibility witness')
        if low_gap>TOL and not remaining:
            mark='excluded'
        elif near:
            mark='compatible'
        else:
            mark='unresolved'
        tie=[j for j in near if set(proofs[j]['tie'])&set(classes['high']) and set(proofs[j]['tie'])&set(classes['low'])]
        decision[name]={'decision':mark,'class_size':len(items),'covered_cells':len(used),'unevaluated_cells':len(remaining),
                    'full_cell_coverage':not remaining,'num_empty_cells':certified_empty,
                    'unresolved_cells':sum(r['kind']=='no_upper' for r in proofs.values()),
                    'class_lower':serial(lower_bound),'class_upper':serial(upper_bound),'certified_all_cells_empty':certified_empty==len(items),
                    'Fclass_minus_Fstar_lower':serial(low_gap),'Fclass_minus_Fstar_upper':serial(up_gap),
                    'witness_slots':near,'has_cross_class_near_optimal_primal_tie':bool(tie),'cross_class_near_optimal_primal_tie_slots':tie,
                    'width_max':max((r['width'] for r in proofs.values() if r['width'] is not None),default=None)}
    joint=decision['high']['decision']=='compatible' and decision['low']['decision']=='compatible'
    cross=global_tie and full['width']<=TOL or any(r['has_cross_class_near_optimal_primal_tie'] for r in decision.values())
    return {'global_lower':full['lower'],'global_upper':full['upper'],'global_bound_width':full['width'],
            'global_nearest_closed':full['tie'],'global_has_actual_cross_class_tie':global_tie,
            'both_classes_compatible_at_tolerance':joint,'near_optimal_same_point_cross_class_tie_verified':cross,
            'max_independent_bound_width':max(widths),'classes':decision,'pref_edges':edge_count,
            'reward_constant':row['reward_constant'],'exact_duplicate_coordinate_actions':row['exact_duplicate_coordinate_actions'],
            'out_of_box_action_slots':row['out_of_box_action_slots'],'lp_calls':row['lp_calls']}


def verify_shard(root,meta,jobs,pairs,info,discrete):
    n=meta['shard']
    path=root/f'shard{n:03d}.jsonl.gz'
    source_meta=root/f'shard{n:03d}.json'
    expected={}
    for job,modes in shard_jobs(jobs,pairs,n,meta['shards'],meta['smoke_pairs'],meta['adaptive']):
        for v in PROTOCOLS:
            for mode in modes:
                expected[job['row'],v,mode]=job
    if (meta['status']!='computed_requires_independent_replay' or meta['population']!='TRAIN'
           or meta['contract_sha256']!=locked() or meta['design_sha256']!=info['sources_sha256']
           or meta['certificates_sha256']!=sha(path) or meta['objective_rows']!=len(expected)):
        raise ValueError(f'TRAIN coordinates/scores or certificates changed at shard {n}')
    for file,digest in meta['source_sha256'].items():
        if sha(TASK/'src'/file)!=digest:
            raise ValueError('Producer changed after computing certificates')
    dest=root/f'shard{n:03d}-verified.jsonl.gz'
    if dest.exists():
        raise FileExistsError(dest)
    rows=[]
    with gzip.open(path,'rt') as file:
        for line in file:
            row=json.loads(line)
            v,mode=row['protocol'],row['mode']
            key=(row['row'],v,mode)
            job=expected.pop(key)
            if any(row[f]!=job[f] for f in ('row','token','session','pair_id','log')) or row['action_ids']!=job['ids'].tolist():
                raise ValueError('Persisted proof refers to the wrong original coordinates or native utility')
            data=primal_plan(job['points'],job['scores'][v],mode)
            verified=analyze(data,row)
            count,slack,flag=job['old'][v,64]
            if count!=row['pref_edges']:
                raise ValueError('Original preference threshold/count changed')
            if mode=='fixed' and not verified['global_lower']-3e-6<=max(0.,slack)<=verified['global_upper']+3e-6:
                raise ValueError('Current fixed minimax interval does not contain the old true box optimum')
            rows.append({k:row[k] for k in ('row','token','session','log','pair_id','protocol','mode','action_ids')}
                        | verified | {'old_fixed_certified':flag,'registered_adaptive_panel':job['pair_id'] in pairs,
                                       'discrete_high_decision':discrete.get(key,'not_computed')})
    if expected:
        raise ValueError('Original scenes missing from the independently replayed shard')
    with gzip.open(dest,'xt',encoding='utf-8') as file:
        for row in rows:
            file.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
    out=root/f'shard{n:03d}-verified.json'
    with out.open('x') as f:
        json.dump({'status':'INDEPENDENT_CONTINUOUS_CERTIFICATE_REPLAY_PASS','population':'TRAIN','lp_calls_during_verification':0,
                   'records':len(rows),'scenes':len({r['row'] for r in rows}),
                   'source_compute_meta_sha256':sha(source_meta),'certificates_sha256':sha(path),
                   'verified_rows_sha256':sha(dest),'source_verify_sha256':sha(Path(__file__)),
                   'contract_sha256':locked()},f,indent=2)
    print(f'{out}: {len(rows)} independent proofs',flush=True)


BOOT=270941


def subgroup(rows):
    if not rows:
        return {'scenes':0,'recordings':0,'pairs':0}
    labels=['high_excluded','low_excluded','both_compatible','same_primal_cross_class_tie','high_unresolved','low_unresolved']
    flags=np.array([[r['classes']['high']['decision']=='excluded',r['classes']['low']['decision']=='excluded',
                     r['both_classes_compatible_at_tolerance'],r['near_optimal_same_point_cross_class_tie_verified'],
                     r['classes']['high']['decision']=='unresolved',r['classes']['low']['decision']=='unresolved'] for r in rows])
    sessions,codes,n=np.unique([r['session'] for r in rows],return_inverse=True,return_counts=True)
    sums=np.zeros((len(sessions),len(labels)));np.add.at(sums,codes,flags)
    weights=np.ones(len(n))/len(n)
    draws=np.random.default_rng(BOOT).multinomial(len(n),weights,size=2000)
    values=(draws@sums)/(draws@n)[:,None]
    cis=np.quantile(values,[.025,.975],axis=0).T
    cpair=len({r['pair_id'] for r in rows})
    return {'scenes':len(rows),'recordings':len(sessions),'pairs':cpair,
            'metrics':{k:{'n':int(flags[:,j].sum()),'fraction':float(flags[:,j].mean()),'95_percent':cis[j].tolist()}
                       for j,k in enumerate(labels)},
            'by_recording':{str(name):{'scenes':int(n[j]),**dict(zip(labels,sums[j].astype(int).tolist(),strict=True))}
                            for j,name in enumerate(sessions)},
            'complete_pairs':sum(n==2 for n in Counter(r['pair_id'] for r in rows).values()),
            'duplicate_coordinate_scenes':sum(r['exact_duplicate_coordinate_actions']>0 for r in rows),
            'no_edge_scenes':sum(r['pref_edges']==0 for r in rows),'constant_reward_scenes':sum(r['reward_constant'] for r in rows),
            'scenes_with_out_of_box_actions':sum(bool(r['out_of_box_action_slots']) for r in rows),
            'max_global_certificate_width':max(r['global_bound_width'] for r in rows),
            'max_any_certificate_width':max(r['max_independent_bound_width'] for r in rows),
            'lp_calls':sum(r['lp_calls'] for r in rows),
            'classes':{s:{'counts':dict(Counter(r['classes'][s]['decision'] for r in rows)),
                        'solved_cells':sum(r['classes'][s]['covered_cells'] for r in rows),
                        'empty_cells':sum(r['classes'][s]['num_empty_cells'] for r in rows),
                        'early_stop_scenes':sum(r['classes'][s].get('unevaluated_cells',0)>0 for r in rows)}
                       for s in ('high','low')},
            'discrete_to_continuous_high':{a:dict(Counter(r['classes']['high']['decision'] for r in rows if r['discrete_high_decision']==a))
                    for a in ('excluded','compatible','unresolved','not_computed')}}


def aggregate(root):
    p=load_json(root/'shard000.json')
    n=p['shards']
    rows=[]; covers={}; identity=set()
    series=('shards','smoke_pairs','adaptive','contract_sha256','population','design_sha256','source_sha256')
    for j in range(n):
        l=root/f'shard{j:03d}-verified.jsonl.gz'; v=root/f'shard{j:03d}-verified.json'
        r=load_json(v); meta=root/f'shard{j:03d}.json'; m=load_json(meta)
        if (r['status']!='INDEPENDENT_CONTINUOUS_CERTIFICATE_REPLAY_PASS' or r['source_compute_meta_sha256']!=sha(meta)
               or r['verified_rows_sha256']!=sha(l) or r['source_verify_sha256']!=sha(Path(__file__))
               or r['contract_sha256']!=locked() or m['shard']!=j or any(m[s]!=p[s] for s in series)):
            raise ValueError('Missing independent replay or mixed shards')
        covers[v.name]=sha(v)
        with gzip.open(l,'rt') as f:
            for line in f:
                row=json.loads(line); key=(row['row'],row['protocol'],row['mode'])
                if key in identity:
                    raise ValueError('Repeated scene/protocol/mode')
                rows.append(row);identity.add(key)
    full=not p['smoke_pairs']
    modes={}
    for version in PROTOCOLS:
        modes[version]={}
        for mode in MODES:
            present=[r for r in rows if (r['protocol'],r['mode'])==(version,mode)]
            expected=(2048 if mode=='fixed' or p['adaptive']=='all' else 512) if full else 2*p['smoke_pairs']
            if len(present)!=expected:
                raise ValueError('Required full and adaptive sample sizes were not preserved')
            modes[version][mode]={'all':subgroup(present),
                                   'registered_512':subgroup([r for r in present if r['registered_adaptive_panel']]),
                                   'old_fixed_certified':subgroup([r for r in present if r['old_fixed_certified']]),
                                   'old_fixed_not_certified':subgroup([r for r in present if not r['old_fixed_certified']])}
    result={'status':'FULL_CONTINUOUS_RANKING_CELL_AUDIT_PASS' if full else 'DSW_CONTINUOUS_RANKING_CPU_GATE_ONLY',
            'population':'TRAIN','test_or_tune_data_read':False,'scope':'nearest command in the actual fixed native menu',
            'tolerance':TOL,'closed_ties_allow_favorable_assignment':True,'verified_proofs':len(rows),
            'contract_sha256':p['contract_sha256'],'bootstrap_seed':BOOT,'bootstrap_draws':2000,
            'receipt_sha256_by_shard':covers,'protocols':modes}
    with (root/'summary.json').open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(f'Independently verified {len(rows)} scene/protocol/mode rows',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--shard',type=int)
    p.add_argument('--aggregate',action='store_true')
    a=p.parse_args()
    a.root=a.root.resolve()
    if (a.shard is None)==(not a.aggregate) or not a.root.is_relative_to(TASK):
        p.error('Use one existing local --shard or --aggregate')
    if a.aggregate:
        aggregate(a.root)
    else:
        jobs,info,pairs,old=load_inputs()
        m=load_json(a.root/f'shard{a.shard:03d}.json')
        verify_shard(a.root,m,jobs,pairs,info,old)


if __name__=='__main__':
    main()
