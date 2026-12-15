"""Describe matched score differences of the three preselected first-backbone policies."""
from pathlib import Path

import numpy as np

from features_data import TASK
from hug_compare_frozen import load as hug
from qwen_final_report import load_rows
from qwen_isolated_final import read, sha, staged, store


def summarize(values, blocks, seed=270992):
    v = np.asarray(values, dtype=float)
    keys, inv = np.unique(blocks, return_inverse=True)
    total = np.bincount(inv, weights=v)
    count = np.bincount(inv)
    rng = np.random.default_rng(seed)
    draw = rng.integers(len(keys),size=(5000,len(keys)))
    replicates = total[draw].sum(1) / count[draw].sum(1)
    return {'mean':float(v.mean()), 'ci95':np.quantile(replicates,[.025,.975]).tolist(), 'blocks':len(keys)}


def hug_account():
    _, primary, primary_sha = hug('primary')
    _, control, control_sha = hug('control')
    reference = read(TASK/'records/frozen-hug-strict.json')
    if [primary_sha,control_sha] != reference['input_summary_sha256']:
        raise ValueError('HUGSIM inputs differ from the accepted S0 run')
    keys = ('pdms','rc','hdscore','nc','dac','ttc','c')
    rows = sorted(reference['per_scenario'],key=lambda row:row['scenario'])
    matrices = {}
    units = [r['reconstruction'] for r in rows]
    error = 0.
    for arm, source, name in [('primary',primary,'learned'),('control',control,'learned'),
                              ('native',primary,'native-il'),('repeat_native',control,'native-il')]:
        arr = np.array([[source[r['scenario'],name]['official'][k] for k in keys] for r in rows])
        if not np.allclose(arr[:,2],[r[arm] for r in rows],rtol=0,atol=1e-12):
            raise ValueError('Official HD no longer matches the paired table')
        error = max(error,float(np.max(np.abs(arr[:,0]*arr[:,1]-arr[:,2]))))
        matrices[arm] = arr
    if error > 1e-10:
        raise ValueError('The official episode score has additional factors')
    result = {}
    for name in ('control','native'):
        a,b = matrices['primary'],matrices[name]
        plan = (a[:,0]-b[:,0])*(a[:,1]+b[:,1])/2
        route = (a[:,1]-b[:,1])*(a[:,0]+b[:,0])/2
        diff = a[:,2]-b[:,2]
        if not np.allclose(plan+route,diff,rtol=0,atol=1e-10):
            raise ValueError('Multiplicative accounting does not reconstruct the published HD score')
        result[name] = {k:summarize(v,units) for k,v in [('pdms_contribution',plan),
                        ('route_completion_contribution',route),('total_hd_difference',diff)]}
    return {'scenarios':len(rows),'reconstructions':len(set(units)),'per_episode_max_product_error':error,
            'arm_means':{arm:dict(zip(keys,arr.mean(0).tolist())) for arm,arr in matrices.items()},
            'primary_minus':result,'native_run_sha256':reference['input_summary_sha256']}


def nav_account():
    source = read(TASK/'records/frozen-navsim-paired.json')
    root = TASK/'results/frozen-primary-v1'
    result = {}
    for protocol in ('v2','v1'):
        spec = source['protocols'][protocol]
        receipt = read(root/protocol/'complete.json')
        arms = {'primary':spec['primary'],'control':spec['control'],'native':'public-il'}
        scores = {}
        for arm, name in arms.items():
            csv = root/protocol/name/'per-scene.csv.gz'
            if sha(csv) != receipt['models'][name]['files_sha256']['per-scene.csv.gz']:
                raise ValueError('Frozen per-scene source changed')
            table = load_rows(csv)
            if arm == 'primary' and protocol == 'v2':
                tokens = sorted(table)
                blocks = np.asarray([table[t]['log_name'].rsplit('_',2)[0] for t in tokens])
                if len(tokens) != 12146 or len(set(blocks)) != 44:
                    raise ValueError('Wrong NAVTEST cohort')
            if set(table) != set(tokens):
                raise ValueError('Pairs have different scene identifiers')
            scores[arm] = np.array([float(table[t]['score'])*100 for t in tokens])
            if abs(scores[arm].mean()-spec['all_scores'][name]) > 1e-8 or np.any(scores[arm] < 0):
                raise ValueError('Per-scene execution score does not reproduce its published aggregate')
        contrasts = {}
        for comp in ('control','native'):
            a,b = scores['primary'],scores[comp]
            cells = {}
            for av in (False,True):
                for bv in (False,True):
                    take = ((a > 0) == av) & ((b > 0) == bv)
                    tag = ('positive' if av else 'zero')+'_vs_'+('positive' if bv else 'zero')
                    cells[tag] = {'scenes':int(take.sum()),'full_denominator_contribution_pp':
                                  summarize(np.where(take,a-b,0.),blocks)}
            if (sum(c['scenes'] for c in cells.values()) != len(tokens)
                    or abs(sum(c['full_denominator_contribution_pp']['mean'] for c in cells.values())-(a-b).mean()) > 1e-9):
                raise ValueError('Zero transitions do not partition the exact paired difference')
            contrasts[comp] = {'cells':cells,'total_pp':summarize(a-b,blocks)}
        result[protocol] = {'scenes':len(tokens),'arms':arms,'primary_minus':contrasts,
                            'official_sha256':sha(root/protocol/'complete.json')}
    return result


if __name__ == '__main__':
    output = TASK/'results/frozen-execution-accounting'
    with staged(output) as staging:
        store(staging/'complete.json',{'status':'accepted_frozen_official_score_accounting',
              'HUGSIM':hug_account(),'NAVTEST':nav_account(),'bootstrap_draws':5000,
              'contract_sha256':sha(TASK/'research/frozen-execution-diagnostics.md'),'source_sha256':sha(Path(__file__))})
