"""Validate the single new rollout arm against frozen, native, matched references."""

import argparse
import asyncio
from collections import Counter
import csv

import numpy as np

from navsafe_expert_comparison import ARMS as LOCAL_ARMS, EXPERT_NAMES, LOCAL, LOCAL_NAMES, ROOT, verify
from navsafe_hard_reference import OLD_NAMES
from policy import RUNTIME, read, sha
from submit_campaign import BASELINE
from ungated_entry import ALPA, ARM, NAV, LOCK


NAV_CASES = ('paired-gate-v1', *(f'balanced-shard-{i:02}-v1' for i in range(4)))
ALPA_CASES = ('paired-gate-v1', *(f'shard-{i:02}-v1' for i in range(16)))


def nav(mode):
    from navsafe_runner import write

    reference, new = [read(root/'freeze.json') for root in (ROOT, NAV)]
    if {k:v for k,v in reference.items() if k != 'frozen_weights'} != {k:v for k,v in new.items() if k != 'frozen_weights'}:
        raise ValueError('All five existing NavSafe references and the new arm must share the native physical freeze')
    expected = set(reference['gate_tokens'] if mode == 'gate' else [row['token'] for row in reference['rows']])
    sets = ((NAV, NAV_CASES, (ARM,)), (ROOT, OLD_NAMES, BASELINE), (LOCAL, LOCAL_NAMES, LOCAL_ARMS), (ROOT, EXPERT_NAMES, ('expert',)))
    merged = {key: {} for key in sorted(expected)}
    for root, labels, arms in sets:
        source = verify(root, labels[:1] if mode == 'gate' else labels, arms)
        if set(source) != expected:
            raise ValueError(f'Incomplete frozen native NavSafe roster {root}')
        for scene, rows in source.items():
            merged[scene].update(rows)
    references = (*BASELINE, *LOCAL_ARMS, 'expert')
    recs = {row['token']: row['source_recording'] for row in reference['rows']}
    for scene, observations in merged.items():
        if any(row['observed']['first'] != observations[ARM]['observed']['first'] for row in observations.values()):
            raise ValueError(f'Native initial handoff differs for the ungated NavSafe actor: {scene}')
    results = {}
    main = [v[ARM] for v in merged.values()]
    ds = float(np.mean([item['score'] for item in main if item['state'] == 'SCORED']))
    for arm in references:
        samples = [(scene, rows[ARM]['score'], rows[arm]['score']) for scene,rows in merged.items()
                   if rows[ARM]['state'] == rows[arm]['state'] == 'SCORED']
        delta = np.array([a-b for _,a,b in samples])
        status = {'paired_scorable': len(samples), 'paired_score_mean': float(np.mean([b for _,_,b in samples])),
                  'delta': float(delta.mean()), 'win_loss_tie': [int((delta>0).sum()), int((delta<0).sum()), int((delta==0).sum())]}
        if mode == 'full':
            ids, index = np.unique([recs[scene] for scene,_,_ in samples], return_inverse=True)
            weight = np.random.default_rng(271011).multinomial(len(ids), np.full(len(ids), 1/len(ids)), size=10000)
            q = weight@np.bincount(index, weights=delta)/(weight@np.bincount(index))
            status.update({'source_recordings': len(ids), 'ci95_source_recordings': np.quantile(q,[.025,.975]).tolist()})
        results[arm] = status
    output = NAV/f'matched-{mode}'
    output.mkdir(parents=True, exist_ok=True)
    table = output/'paired-scenes.csv'
    with table.open('w') as file:
        writer = csv.writer(file)
        writer.writerow(['scene', 'source_recording', ARM, *references])
        writer.writerows([scene, recs[scene], *(v[arm]['score'] for arm in (ARM,*references))] for scene,v in merged.items())
    write(output/'complete.json', {'status': 'UNGATED_NAVSAFE_ORIGINAL_NATIVE_MATCHED', 'scope': mode, 'scenes': len(expected),
          'main': {'name': ARM, 'score': ds, 'scored': sum(x['state']=='SCORED' for x in main),
                   'native_successes': sum(x['success'] for x in main), 'termination': dict(Counter(x['reason'] for x in main))},
          'comparisons': results, 'routing_actor_sha256': sha(LOCK), 'scene_score_sha256': sha(table), 'existing_references_reused': True})


def alpa(mode):
    from alpasim_paired import bootstrap
    from alpa_runner import SEED, gather, population, write

    source = RUNTIME/'alpasim'
    old = source/'paired-aggregate-v1'
    local = source/'local-consensus/paired-aggregate-v1'
    own = ALPA/'native-aggregate-v1'
    frozen = sorted(population())
    if mode == 'engineering':
        paths = (ALPA/'dsw-v1', source/'dsw-v2')
        fresh, previous = [asyncio.run(gather([path], list(arms), full=False))[0]
                           for path,arms in zip(paths,((ARM,),BASELINE),strict=True)]
        if set(fresh) != set(previous) or len(fresh) != 1:
            raise ValueError('Engineering must use the exact same true six-camera AlpaSim scene')
        scene, = fresh
        if fresh[scene]['first'] != previous[scene]['first']:
            raise ValueError('Ungated engineering image, timing, navigation or dynamics differs from the verified prior run')
        receipts = [sha(path/'native-rpc-proof.json') for path in paths]
        arm = fresh[scene]['arms'][ARM]
        write(paths[0]/'matched-input-dsw.json', {'status': 'UNGATED_ALPASIM_DSW_NATIVE_INPUT_MATCHED', 'scene': scene,
              'first_observation': fresh[scene]['first'], 'real_decisions': arm['decisions'], 'native_driver_proofs_sha256': receipts,
              'actual_policy_trace_sha256': arm['trace_sha256'], 'actor_sha256': sha(LOCK)})
        return
    expected = set(frozen[:16] if mode == 'gate' else frozen)
    if mode == 'full':
        pools = [(root, read(root/'first-and-native.json')) for root in (own, old, local)]
    else:
        gate_paths = [ALPA/'paired-gate-v1', source/'paired-gate-v1', source/'local-consensus/paired-gate-v1']
        pools = [(root, asyncio.run(gather([root], list(arms), full=False))[0]) for root,arms in zip(gate_paths, ((ARM,),BASELINE,LOCAL_ARMS), strict=True)]
    if any(set(table) != expected for _,table in pools):
        raise ValueError('Only pair identical original eval875 clip IDs across readouts')
    first = [data for _,data in pools]
    for scene in expected:
        if any(other[scene]['first'] != first[0][scene]['first'] for other in first[1:]):
            raise ValueError(f'Nonnative or different embedded AlpaSim image stream at {scene}')
    if mode == 'gate':
        output = ALPA/'matched-gate'
        output.mkdir(exist_ok=True)
        write(output/'complete.json', {'status': 'UNGATED_ALPASIM_INITIAL_HANDOFFS_MATCHED', 'scenes': len(expected),
                                      'existing_references_reused': True, 'arm_native_rpc_sha256': sha(pools[0][0]/'native-rpc-proof.json')})
        return
    merged, totals = {}, {}
    for root, readout in pools:
        receipt = read(root/'complete.json')
        if (receipt['clips_sha256'] != sha(root/'clips.csv') or receipt['trace_and_receipt_sha256'] != sha(root/'first-and-native.json')
                or receipt['seed'] != SEED or receipt['scenes'] != 875):
            raise ValueError(f'Unverified native AlpaSim aggregate {root}')
        with (root/'clips.csv').open() as stream:
            for row in csv.DictReader(stream):
                scene = row.pop('clip')
                if scene not in readout or set(readout[scene]['arms']) != set(row):
                    raise ValueError(f'Mismatched native score table at {root}/{scene}')
                merged.setdefault(scene, {}).update({k:float(v) for k,v in row.items()})
        totals.update(receipt['metrics'])
    controls = (*BASELINE,*LOCAL_ARMS)
    matrix = np.array([[merged[clip][arm] for arm in (ARM,*controls)] for clip in sorted(expected)])
    deltas = matrix[:,:1]-matrix[:,1:]
    cis = bootstrap(deltas,270986)
    output = ALPA/'matched-full'
    output.mkdir(exist_ok=True)
    table = output/'paired-clips.csv'
    with table.open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['clip', ARM, *controls])
        writer.writerows([clip, *values] for clip,values in zip(sorted(expected), matrix, strict=True))
    write(output/'complete.json', {'status': 'UNGATED_ALPASIM_ORIGINAL_NATIVE_MATCHED', 'scenes': len(expected),
          'score_means': dict(zip((ARM,*controls), matrix.mean(axis=0).tolist(), strict=True)), 'native_metrics': totals,
          'paired_scene_score': {arm:{'delta':float(deltas[:,i].mean()), 'ci95_paired_clip':cis[i]} for i,arm in enumerate(controls)},
          'native_input_sha256': {str(root):sha(root/'first-and-native.json') for root,_ in pools}, 'routing_actor_sha256': sha(LOCK),
          'scene_score_sha256': sha(table), 'existing_references_reused': True})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('domain', choices=('navsafe', 'alpasim'))
    parser.add_argument('scope', choices=('engineering', 'gate', 'full'))
    args = parser.parse_args()
    if args.domain == 'navsafe' and args.scope == 'engineering':
        parser.error('Use verify_nav_smoke for NavSafe engineering')
    (nav if args.domain == 'navsafe' else alpa)(args.scope)
