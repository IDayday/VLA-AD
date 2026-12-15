"""Decompose the actual corrected-heading HUGSIM product scores on native ticks."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from anchor_explore import TASK, digest, read, unchanged
from bc_expand import bind
from hug_panel import CONTROLLER, hug
from hug_pairs import episode
from hug_search import RUNTIME


ROOT = TASK/'runtime/edge-target-explore/hug-native-quality'
MAIN = 'anchor-bc-mean-joint-a33'
CONTROLS = ('anchor-bc-mean-pure-control','expert')
ARMS = (MAIN,*CONTROLS)
QA = ('nc','dac','ttc','c')
EFFECTS = ('HD','route','nc','dac','ttc','c','quality')
TOLERANCE = 1e-11
PAIR_SEED = 271160


def product_attribution(a,b,c):
    """Return the exact three-factor attribution from the all-ones reference."""
    return np.stack(((a-1)*(1/3+(b+c)/6+b*c/3),
                     (b-1)*(1/3+(a+c)/6+a*c/3),
                     (c-1)*(1/3+(a+b)/6+a*b/3)),axis=1)


def actual(item):
    arm,key=item
    folder=RUNTIME/arm/'full'/'episodes'/arm/key
    scenario, identity=episode(folder/'accepted.json')
    official_path=folder/'OFFICIAL_METRICS.json'
    official=read(official_path)
    receipt=read(folder/'COMPLETE.json')
    times=sorted((float(t),values) for t,values in official['details'].items())
    clock=np.array([tick for tick,_ in times])
    values=np.array([[d[k] for k in (*QA,'pdms')] for _,d in times],dtype=np.float64)
    if (scenario!=key or identity['controller']!=CONTROLLER or not len(times) or len(times)!=receipt['frames']
            or not np.isfinite(values).all() or np.any((values<0)|(values>1))
            or (len(clock)>1 and np.max(abs(np.diff(clock)-.25))>1e-6)):
        raise ValueError(f'Changed raw native scores or ticks for {arm}/{key}')
    nc,dac,ttc,c,q=values.T
    tick_reproduction=nc*dac*(5*ttc+2*c)/7
    tic=product_attribution(nc,dac,ttc)
    comfort=product_attribution(nc,dac,c)
    terms=np.column_stack(((5*tic[:,0]+2*comfort[:,0])/7,
                           (5*tic[:,1]+2*comfort[:,1])/7,
                           5*tic[:,2]/7,2*comfort[:,2]/7))
    native_q=identity['metrics']['pdms']
    rc=identity['metrics']['rc']
    hd=identity['metrics']['hdscore']
    current={k:float(v) for k,v in identity['metrics'].items()}
    faults=np.array([np.max(abs(q-tick_reproduction)),np.max(abs(q-1-terms.sum(1))),
                     abs(q.mean()-native_q),abs(rc*native_q-hd),
                     max(abs(current[k]-official[k]) for k in (*QA,'rc','hdscore','pdms'))])
    if np.max(faults)>TOLERANCE:
        raise ValueError(f'Native tick equation or episode product does not match: {arm}/{key} {faults.tolist()}')
    stamp={k:identity[k] for k in ('first','seed','session_seed','scenario','controller','reconstruction','receipt')}
    return arm,key,{'identity':stamp,'frames':len(times),'official_metrics_sha256':digest(official_path),
                    'rc':rc,'hd':hd,'quality':native_q,'from_all_ones':dict(zip(QA,terms.mean(0).tolist(),strict=True)),
                    'errors':dict(zip(('tick_score','tick_share_sum','mean_episode_quality','episode_hd','native_digest_values'),
                                      faults.tolist(),strict=True))}


def differences(a,b):
    g=(a['quality']+b['quality'])/2
    r=(a['rc']+b['rc'])/2
    route=(a['rc']-b['rc'])*g
    quality=(a['quality']-b['quality'])*r
    shares=np.array([r*(a['from_all_ones'][k]-b['from_all_ones'][k]) for k in QA])
    observed=a['hd']-b['hd']
    errors=(abs(quality-shares.sum()),abs(observed-route-shares.sum()))
    if max(errors)>TOLERANCE:
        raise ValueError('The complete paired quality share failed to reconstruct observed HD')
    return np.array([observed,route,*shares,quality]),errors


def split_summary(ids, report, effect):
    item=report[MAIN]
    groups, memberships, totals=np.unique([item[t]['identity']['reconstruction'] for t in ids],return_inverse=True,return_counts=True)
    boot=np.random.default_rng(PAIR_SEED).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=10000)
    denominator=boot@totals
    measures={}
    for arm in CONTROLS:
        population=np.asarray([effect[arm][t] for t in ids])
        contribution=np.stack([np.bincount(memberships,weights=column,minlength=len(groups)) for column in population.T],axis=1)
        sampled=(boot@contribution)/denominator[:,None]
        quantiles=np.quantile(sampled,[.025,.975],axis=0).T
        measures[arm]={k:{'delta':float(value),'reconstruction_ci95':ci.tolist()}
                       for k,value,ci in zip(EFFECTS,population.mean(0),quantiles,strict=True)}
    arm_means={}
    for arm,rows in report.items():
        arm_means[arm]={'ticks':sum(rows[k]['frames'] for k in ids),
                        **{metric:float(np.mean([rows[k][metric] for k in ids])) for metric in ('hd','rc','quality')},
                        'component_deficits':{v:float(np.mean([rows[k]['from_all_ones'][v] for k in ids])) for v in QA}}
    return {'episodes':len(ids),'reconstructions':len(groups),'arm_means':arm_means,'B_minus':measures}


def run():
    roster_path=Path(hug.simulator_run.POPULATION)
    roster=read(roster_path)
    keys=[r['scenario_id'] for r in roster]
    if len(keys)!=436 or len(set(keys))!=436 or len({r['reconstruction'] for r in roster})!=81:
        raise ValueError('Expected the complete original 436/81 corrected-heading scenario population')
    signatures={}
    for arm in ARMS:
        native=RUNTIME/arm/'full'/'complete.json'
        current=read(native)
        protocol=native.with_name('protocol.json')
        if ((current['controller'],current['scenes'],current['reconstructions'])!=(CONTROLLER,436,81)
                or current['protocol_sha256']!=digest(protocol)):
            raise ValueError('Official corrected-heading native aggregate changed')
        signatures[arm]={'native':bind(native),'protocol':bind(protocol)}
    report={arm:{} for arm in ARMS}
    with ThreadPoolExecutor(6) as workers:
        for arm,key,tick in workers.map(actual,((arm,key) for arm in ARMS for key in keys)):
            report[arm][key]=tick
    outside=defaultdict(list)
    for row in roster:outside[row['dataset']].append(row['scenario_id'])
    membership=('first','seed','session_seed','scenario','controller','reconstruction')
    worst_split=0.
    each={arm:{} for arm in CONTROLS}
    for key in keys:
        main=report[MAIN][key]
        for arm in CONTROLS:
            other=report[arm][key]
            if any(main['identity'][k]!=other['identity'][k] for k in membership):
                raise ValueError('Native compared policies did not start in the same scenario')
            vector, error=differences(main,other)
            worst_split=max(worst_split,*error)
            each[arm][key]=vector
    intervals={label:split_summary(ids,report,each) for label,ids in {'full':keys,**outside}.items()}
    for arm,info in signatures.items():
        expected=read(TASK/info['native']['path'])['scores']['hdscore']
        if abs(intervals['full']['arm_means'][arm]['hd']-expected)>TOLERANCE:
            raise ValueError('The public full HUGSIM score must reproduce from the paired scene ledger')
    checks={k:max(item['errors'][k] for rows in report.values() for item in rows.values())
            for k in next(iter(report[MAIN].values()))['errors']}
    checks['paired_hd_and_quality_reconstruction_max_abs']=worst_split
    output=ROOT/'scenes.json'
    unchanged(output,{'tick_checks':checks,'actual_scenes':report,'metrics':list(EFFECTS),
                      'paired_episode_terms':{arm:{k:v.tolist() for k,v in rows.items()} for arm,rows in each.items()}})
    result={'controller':CONTROLLER,'actual_frames':sum(value['frames'] for arm in report.values() for value in arm.values()),
            'native_episodes':3*len(keys),'audited_equations':checks,'native':signatures,
            'roster':{'path':str(roster_path),'sha256':digest(roster_path)},
            'paired_bootstrap':{'clusters':'reconstruction','seed':PAIR_SEED,'draws':10000},
            'per_episode_details':bind(output),'groups':intervals}
    unchanged(ROOT/'paired.json',result)
    print('checks',checks,'ticks',result['actual_frames'],flush=True)
    for label, rows in intervals.items():
        print(label,rows['episodes'],rows['reconstructions'],{name:{k:round(v['delta'],5) for k,v in shares.items()}
                                                               for name,shares in rows['B_minus'].items()},flush=True)


if __name__=='__main__':
    run()
