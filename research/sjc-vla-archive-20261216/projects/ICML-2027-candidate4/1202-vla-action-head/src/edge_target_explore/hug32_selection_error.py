"""Audit the frozen HUGSIM 32-selection panel on previously verified full strategies."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

import anchor_hug
from anchor_explore import TASK, digest, read, unchanged
from bc_expand import bind
from hug_panel import CONTROLLER
from hug_search import RUNTIME, episode


ROOT=TASK/'runtime/edge-target-explore/hug32-selection-error'
B='anchor-bc-mean-joint-a33'
PANEL=TASK/'runtime/edge-target-explore/anchor-probe/hug-roster.json'
LEDGER=TASK/'results/evening-scorecard/hugsim/episodes'/CONTROLLER
IDENTITY=('first','scenario','seed','session_seed','controller','reconstruction')


def protocol(path,arm):
    conf=read(path)
    if conf['controller']!=CONTROLLER or set(conf['models'])!={arm} or conf['engineering']:
        raise ValueError('Expected one verified corrected-heading physical policy in the native run')
    model=conf['models'][arm]
    for kind in ('plugin','weights'):
        if kind in model and digest(Path(model[kind]))!=model[kind+'_sha256']:
            raise ValueError(f'Policy identity changed: {arm} {kind}')
    return conf


def photograph():
    dest=ROOT/'frozen-roster.json'
    if dest.exists():
        return read(dest)
    full=Path(anchor_hug.hug.simulator_run.POPULATION)
    original=read(PANEL)
    if original['full']!=digest(full):
        raise ValueError('The fixed earlier 32 panel must point to the same official 436 roster')
    body={}
    for proof in sorted(RUNTIME.glob('*/full/complete.json')):
        arm=proof.parent.parent.name
        accepted=read(proof)
        cfg=proof.with_name('protocol.json')
        if (accepted['scenes'],accepted['reconstructions'],accepted['controller'])!=(436,81,CONTROLLER):
            raise ValueError('Found an ambiguous native full corrected-heading result')
        if digest(cfg)!=accepted['protocol_sha256']:
            raise ValueError('A completed full run has changed configuration')
        protocol(cfg,arm)
        gate=proof.parent.parent/'gate/complete.json'
        independent=None
        if gate.is_file():
            i=read(gate)
            gate_cfg=gate.with_name('protocol.json')
            if i['controller']==CONTROLLER and i['scenes']==32 and digest(gate_cfg)==i['protocol_sha256']:
                c=protocol(gate_cfg,arm)
                expected={r['scenario_id'] for r in original['scenes']}
                # Actual accepted files determine the set, even if the protocol names it differently.
                observed={p.parent.relative_to(gate.parent/'episodes'/arm).as_posix()
                          for p in (gate.parent/'episodes'/arm).rglob('accepted.json')}
                if observed==expected:
                    if protocol(cfg,arm)['models']!=c['models']:
                        raise ValueError('Standalone panel and full run used different policies')
                    independent={'proof':bind(gate),'protocol':bind(gate_cfg)}
        body[arm]={'complete':bind(proof),'protocol':bind(cfg),'exact_independent_32':independent}
    if B not in body or len(body)<3:
        raise ValueError('Require matched original B and independent historical strategies')
    frozen={'locked_utc':datetime.now(timezone.utc).isoformat(),'compare_controller':CONTROLLER,
            'panel':bind(PANEL),'complete_population':{'path':str(full),'sha256':digest(full)},
            'models':body,'fixed_anchor':B,'validation_policies':[m for m in body if m!=B],
            'rule':['same complete physical population','original 32 cases','each historical policy weight one',
                    'use within-full panel races for across-policy comparison; show independent rollout difference separately']}
    unchanged(dest,frozen)
    print('frozen native policies',list(body),flush=True)
    return frozen


def load_verified_full(arm,receipts,keys,native_hd):
    cached=LEDGER/(arm+'.json')
    if cached.is_file():
        ledger=read(cached)
        if ledger['proof']!=receipts['complete']['sha256']:
            raise ValueError(f'Stale accepted token ledger for {arm}')
        result=ledger['episodes']
    else:
        path=RUNTIME/arm/'full/episodes'/arm
        with ThreadPoolExecutor(10) as workers:
            result=dict(workers.map(episode,[path/token/'accepted.json' for token in keys]))
    if (set(result)!=set(keys) or set(a['controller'] for a in result.values())!={CONTROLLER}
            or len({a['reconstruction'] for a in result.values()})!=81
            or abs(np.mean([a['metrics']['hdscore'] for a in result.values()])-native_hd)>1e-10):
        raise ValueError(f'Invalid actual full episode coverage, controller or HD aggregation for {arm}')
    return result


def values(source,tokens):
    return np.array([source[t]['metrics']['hdscore'] for t in tokens])


def identical(a,b,keys):
    return all(tuple(a[k][x] for x in IDENTITY)==tuple(b[k][x] for x in IDENTITY) for k in keys)


def status(estimate,target):
    error=np.asarray(estimate)-np.asarray(target)
    return {'mean_signed_error':float(np.mean(error)),'mean_absolute_error':float(np.mean(np.abs(error))),
            'median_absolute_error':float(np.median(np.abs(error))),'max_absolute_error':float(np.max(np.abs(error))),
            'spearman_rank':float(spearmanr(estimate,target).statistic),'kendall_rank':float(kendalltau(estimate,target).statistic),
            'predicted_at_or_above_045':int((np.asarray(estimate)>=.45).sum()),
            'predicted_045_but_actually_below':int(((np.asarray(estimate)>=.45)&(np.asarray(target)<.45)).sum()),
            'predicted_below_045_but_actually_above':int(((np.asarray(estimate)<.45)&(np.asarray(target)>=.45)).sum())}


def evaluate():
    frozen=photograph()
    full=Path(frozen['complete_population']['path'])
    if digest(full)!=frozen['complete_population']['sha256'] or bind(PANEL)!=frozen['panel']:
        raise ValueError('Neither the historical roster nor the chosen 32 may shift')
    by_source=defaultdict(list)
    complete=read(full)
    tokens=[r['scenario_id'] for r in complete]
    small=read(PANEL)['scenes']
    panel=[r['scenario_id'] for r in small]
    panel_by_source=defaultdict(list)
    for r in complete:
        by_source[r['dataset']].append(r['scenario_id'])
    for r in small:
        panel_by_source[r['dataset']].append(r['scenario_id'])
    weights={k:len(v)/len(tokens) for k,v in by_source.items()}
    if len(tokens)!=436 or len(set(tokens))!=436 or len(set(panel))!=32 or set(panel)-set(tokens) or sorted(map(len,panel_by_source.values()))!=[8]*4:
        raise ValueError('Broken fixed 436/32 scenario structure')
    obs={}
    policies=frozen['models']
    for name,r in policies.items():
        cfg=TASK/r['protocol']['path']
        target=TASK/r['complete']['path']
        if bind(cfg)!=r['protocol'] or bind(target)!=r['complete']:
            raise ValueError('The pre-audit signed frozen official roster changed')
        v=read(target)
        obs[name]=load_verified_full(name,r,tokens,v['scores']['hdscore'])
    baseline=obs[B]
    reference_full=float(values(baseline,tokens).mean())
    if any(not identical(obs[n],baseline,tokens) for n in policies):
        raise ValueError('A full policy differs from B on the first causal state or simulator identity')
    # Every historical estimator uses the same within-full 32 case extraction.
    comparison={}
    for name in frozen['validation_policies']:
        track=obs[name]
        truth=float(values(track,tokens).mean())
        sample=float(values(track,panel).mean())
        delta=values(track,panel)-values(baseline,panel)
        matched=reference_full+float(delta.mean())
        weighted=reference_full+sum(weights[k]*float((values(track,v)-values(baseline,v)).mean())
                                    for k,v in panel_by_source.items())
        row={'true_full_436':truth,'raw_32':sample,'paired_32_anchored_to_B':matched,'four_source_weighted_paired_32':weighted}
        comparison[name]={**row,'absolute_errors':{k:abs(s-truth) for k,s in row.items() if k!='true_full_436'}}
    metrics={}
    target=[r['true_full_436'] for r in comparison.values()]
    for k in ('raw_32','paired_32_anchored_to_B','four_source_weighted_paired_32'):
        metrics[k]=status([r[k] for r in comparison.values()],target)
    independent={}
    gate_scores={}
    for name,r in policies.items():
        gate=r['exact_independent_32']
        if gate is None:
            continue
        gpath=TASK/gate['proof']['path']
        if bind(gpath)!=gate['proof'] or bind(TASK/gate['protocol']['path'])!=gate['protocol']:
            raise ValueError('The independent gate receipt changed')
        leaf=gpath.parent/'episodes'/name
        with ThreadPoolExecutor(8) as workers:
            g=dict(workers.map(episode,[leaf/key/'accepted.json' for key in panel]))
        if not identical(g,obs[name],panel) or not identical(g,baseline,panel):
            raise ValueError(f'The standalone gate initial identity differs for {name}')
        actual=values(g,panel)
        repeated=values(obs[name],panel)
        if abs(float(actual.mean())-read(gpath)['scores']['hdscore'])>1e-10:
            raise ValueError('Historical standalone gate mean must match the native receipt')
        diff=actual-repeated
        gate_scores[name]=g
        independent[name]={'separate_gate_32_mean':float(actual.mean()),'same_32_from_full_mean':float(repeated.mean()),
           'gate_minus_full_32_mean':float(diff.mean()),'mean_abs_episode_variation':float(np.abs(diff).mean()),
           'median_abs_episode_variation':float(np.median(np.abs(diff))),'max_abs_episode_variation':float(np.abs(diff).max()),
           'changed_native_HD':int((np.abs(diff)>1e-8).sum()),'paired_32_initial_signatures_match':True,
           'full_436':float(values(obs[name],tokens).mean())}
    if B in gate_scores:
        for name,g in gate_scores.items():
            if name==B:
                continue
            independent[name]['gate_pair_B_anchored_436_estimate']=reference_full+float((values(g,panel)-values(gate_scores[B],panel)).mean())
            independent[name]['gate_pair_weighted_B_anchored_436_estimate']=reference_full+sum(
                weights[k]*float((values(g,v)-values(gate_scores[B],v)).mean()) for k,v in panel_by_source.items())
    out={'frozen_roster':bind(ROOT/'frozen-roster.json'),'validation_policies':len(comparison),
         'full_source_counts':{k:len(v) for k,v in by_source.items()},'four_source_weights':weights,
         'anchor_B_full_436':reference_full,'anchor_B_within_full_32':float(values(baseline,panel).mean()),
         'historical_across_policy_error':metrics,'per_policy':comparison,'phase_replay_variation':independent,
         'scope':'Descriptive matched historical model census; historical policies can be correlated and entered via different selection processes.'}
    unchanged(ROOT/'accepted.json',out)
    print(metrics,independent,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('freeze','audit'))
    args=cli.parse_args()
    photograph() if args.action=='freeze' else evaluate()
