"""Refresh verifiable live counts and native scores for the two paired benchmarks."""

import argparse
import asyncio
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from alpa_accept_rpc import check_response
from alpa_runner import EXPECTED_DRIVER, SEED, SIM_RPC_VERSIONS, checked_observation, config_identity, metrics, population, prior_stack
from navsafe_runner import ROOT as NAV, actions
from policy import RUNTIME, TASK, read, sha
from submit_campaign import BASELINE

from alpasim_contract import write


ALPA = RUNTIME / 'alpasim'
ALPA_GATE = ALPA / 'paired-gate-v1'
SIGNATURE = TASK / 'records/edge-cluster/edge-external-interleave-v3-archive/receipt.json'
NAV_GATE = NAV / 'paired-gate-v1'
SNAPSHOT = RUNTIME / 'paired-progress.json'
AUDIT_CACHE = ALPA / 'monitoring-rpc'


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def pair(rows, tokens):
    common, unmatched, mismatches = {}, {arm: [] for arm in BASELINE}, []
    for token in sorted(tokens & rows.keys()):
        arms = rows[token]
        if set(arms) != set(BASELINE):
            for arm in arms:
                unmatched[arm].append(token)
        elif arms[BASELINE[0]]['first'] == arms[BASELINE[1]]['first']:
            common[token] = arms
        else:
            mismatches.append(token)
    report = {'expected_scenes': len(tokens), 'paired_verified': len(common), 'paired_ids': sorted(common),
              'single_arm_only': {arm: len(items) for arm, items in unmatched.items()}, 'single_arm_ids': unmatched,
              'first_observation_mismatch_ids': mismatches,
              'arm_verified': {arm: sum(arm in rows[token] for token in tokens & rows.keys()) for arm in BASELINE},
              'untouched_scenes': len(tokens - rows.keys())}
    return report, common


def collect_navsafe(campaign):
    lock = read(NAV / 'freeze.json')
    frozen = {row['token'] for row in lock['rows']}
    gate = set(lock['gate_tokens'])
    schedule = read(NAV / 'balanced-schedule.json')['layouts']['4']['shards']
    folders = [(NAV_GATE, gate), *((NAV / f'paired-interleave-{i:02}-v3', set(schedule[i])) for i in range(4))]
    if campaign['navsafe_schedule_sha256'] != sha(NAV / 'balanced-schedule.json'):
        raise ValueError('Changed current NavSafe balanced case manifest')
    rows, failed = {}, {}
    frozen_signature = sha(NAV / 'freeze.json')
    for batch, planned in folders:
        for path in (batch / 'episodes').glob('*/*/accepted.json'):
            token, arm = path.parent.parent.name, path.parent.name
            try:
                event = read(path)
                if (token not in planned or arm not in BASELINE or arm in rows.get(token, {}) or event['freeze_sha256'] != frozen_signature
                       or (event['token'], event['arm']) != (token, arm)):
                    raise ValueError('Outside the frozen and unique NavSafe roster')
                attempt = Path(event['run']).resolve(strict=True)
                if attempt.parent != path.parent.resolve():
                    raise ValueError('Native artifact outside its assigned rollout folder')
                is_scored = event['state'] == 'SCORED'
                native = attempt / ('navsafe_metrics.json' if is_scored else 'event_outcome.json')
                output = read(native)
                if (event['state'] not in ('SCORED', 'UNSCORABLE_EVENT_NOT_MET') or sha(native) != event['metric_sha256']
                        or (is_scored and (output['scenario']['token'], output['status'], output['metrics']['driving_score']) !=
                            (token, 'scored', event['score'])) or actions(attempt, False) != event['observed']):
                    raise ValueError('Changed native NavSafe result or executed plan')
                rows.setdefault(token, {})[arm] = {'first': event['observed']['first'], 'score': event['score'],
                                                  'state': event['state'], 'receipt': str(path)}
            except Exception as error:
                failed[f'{token}/{arm}'] = str(error)
    return rows, frozen, gate, failed


async def collect_alpasim(campaign):
    frozen = set(population())
    gate = set(sorted(frozen)[:16])
    folders = [(ALPA_GATE, gate), *((ALPA / f'two-lane-shard-interleave-{i:02}-v3', set(tokens))
                                   for i, tokens in enumerate(campaign['alpa_full_cases']))]
    proof = read(ALPA_GATE / 'native-rpc-proof.json')
    if proof['status'] != 'NATIVE_RPC_PLANS_VERIFIED' or proof['plan_sha256'] != sha(ALPA_GATE / 'plan.json'):
        raise ValueError('The frozen AlpaSim physical RPC calibration is no longer valid')
    known = {entry['session_id']: entry for entry in proof['records']}
    rows, failed, evaluator_cfg, standard_config = {}, {}, None, None
    for batch, planned in folders:
        if not (batch / 'plan.json').exists():
            continue
        plan = read(batch / 'plan.json')
        if {case['clip_id'] for case in plan['cases']} != planned or plan['seed'] != SEED or tuple(plan['arms']) != BASELINE:
            raise ValueError(f'Unexpected participating AlpaSim run: {batch}')
        verified_configs = {}
        for path in batch.glob('rank-*/*/receipts/*.json'):
            dest = path.parents[1]
            try:
                row = read(path)
                clip, arm, session = row['clip_id'], row['model'], row['rollout_uuid']
                rank = int(dest.parent.name.removeprefix('rank-'))
                if (clip not in {case['clip_id'] for case in plan['cases'][rank::plan['ranks']]} or arm not in BASELINE
                        or arm != dest.name or row['seed'] != SEED or row['navigation'] != 'recorded' or not row['success']
                        or row['driver'] != EXPECTED_DRIVER or tuple(row[k] for k in ('runtime', 'renderer', 'physics')) != SIM_RPC_VERSIONS
                        or arm in rows.get(clip, {})):
                    raise ValueError('Outside the frozen and unique paired AlpaSim roster')
                if dest not in verified_configs:
                    identity = config_identity(dest)
                    binding = identity[0], identity[3], identity[4]
                    standard_config = standard_config or binding
                    if binding != standard_config:
                        raise ValueError('AlpaSim model inputs, system control or evaluator changed')
                    evaluator_cfg = dest / 'eval-config.yaml'
                    verified_configs[dest] = True
                rollout = Path(row['rollout_directory']).resolve(strict=True)
                if not rollout.is_relative_to(dest) or rollout.name != session:
                    raise ValueError('Unexpected native AlpaSim artifact directory')
                trace = dest / 'input_trace' / f'{session}.jsonl'
                raw_metrics = rollout / 'metrics.parquet'
                raw_hashes = sha(trace), sha(raw_metrics)
                cache = AUDIT_CACHE / f'{session}.json'
                evidence = known.get(session) or (read(cache) if cache.is_file() else None)
                if not evidence or raw_hashes != (evidence['trace_sha256'], evidence['official_metrics_sha256']):
                    evidence = await check_response(dest, row)
                    write(cache, evidence)
                if (evidence['clip'], evidence['arm'], evidence['session_id'], evidence['seed'], evidence['submitted_poses']) != (
                        clip, arm, session, SEED, 8) or (evidence['trace_sha256'], evidence['official_metrics_sha256']) != raw_hashes:
                    raise ValueError('AlpaSim native action/metric evidence does not match the policy')
                first, previous = None, -1
                with trace.open() as source:
                    for i, line in enumerate(source):
                        decision = json.loads(line)
                        checked_observation(decision, trace, i, previous)
                        previous = decision['t0_us']
                        if i == 0:
                            first = {key: decision[key] for key in ('t0_us', 'seed', 'command', 'observation')}
                if first is None or len(first['observation'].get('capture_sha256', [])) != 22:
                    raise ValueError('AlpaSim lacks a 22-capture pre-control observation')
                rows.setdefault(clip, {})[arm] = {'first': first, 'native_row': row, 'metrics_sha256': raw_hashes[1]}
            except Exception as error:
                failed[str(path.relative_to(ALPA))] = str(error)
    return rows, frozen, gate, failed, evaluator_cfg


def nav_scores(pairs):
    both = {token: arms for token, arms in pairs.items() if all(row['state'] == 'SCORED' for row in arms.values())}
    return {'paired_scorable': len(both), 'score_scale': '0–100', 'scorable_pair_ids': sorted(both),
            'native_event_exclusion_pairs': len(pairs) - len(both),
            'means': {arm: mean(values[arm]['score'] for values in both.values()) if both else None for arm in BASELINE},
            'paired_mean_delta': mean(v[BASELINE[0]]['score'] - v[BASELINE[1]]['score'] for v in both.values()) if both else None}


def alpa_scores(pairs, cfg):
    if not pairs:
        return {'paired_scorable': 0, 'score_scale': '0–1', 'means': {}, 'paired_mean_delta': None}
    prior_stack()
    from aggregate_campaign import aggregate

    lock = digest({token: {arm: row['metrics_sha256'] for arm, row in arms.items()} for token, arms in pairs.items()})
    saved = ALPA / 'monitored-scores' / f'{lock}.json'
    if saved.is_file():
        return read(saved)
    with TemporaryDirectory(dir=RUNTIME, prefix='native-progress-') as folder:
        tables, summaries, criteria = {}, {}, {}
        for arm in BASELINE:
            directory = Path(folder) / arm
            summaries[arm] = aggregate([pairs[token][arm]['native_row'] for token in sorted(pairs)], directory, cfg)
            tables[arm], criteria[arm] = metrics(directory / 'results-summary.json')
            if set(tables[arm]) != set(pairs) or any(tables[arm][token]['rollout_id'] !=
                    f"{SEED}__{pairs[token][arm]['native_row']['rollout_uuid']}" for token in pairs):
                raise ValueError('Partial official scorer returned different rollout identities')
        if criteria[BASELINE[0]] != criteria[BASELINE[1]]:
            raise ValueError('Different official score criteria between matched AlpaSim policies')
        result = {'paired_scorable': len(pairs), 'score_scale': '0–1', 'official_metrics': summaries,
                  'means': {arm: mean(row['score'] for row in tables[arm].values()) for arm in BASELINE},
                  'paired_mean_delta': mean(tables[BASELINE[0]][token]['score'] - tables[BASELINE[1]][token]['score'] for token in pairs),
                  'native_table_sha256': {arm: sha(Path(folder) / arm / 'results-summary.json') for arm in BASELINE},
                  'metric_receipts_sha256': lock}
    write(saved, result)
    return result


def panel(rows, frozen, gate, errors, scores, full, score_dynamic):
    result = {'expected_total': len(frozen), 'provisional_validation_issues': errors}
    for name, ids in (('prespecified_gate', gate), ('dynamic_production', frozen - gate)):
        info, paired = pair(rows, ids)
        info['complete_scope'] = len(paired) == len(ids)
        info['selection'] = ('Prespecified engineering cohort' if name == 'prespecified_gate' else
                             'Completed intersection from scheduled partitions; provisional samples are order- and runtime-selected')
        if name == 'prespecified_gate' or score_dynamic:
            info['native_scores'] = scores(paired)
        result[name] = info
    if full.is_file():
        result['official_full'] = {'receipt': str(full), 'sha256': sha(full), 'results': read(full)}
        rpc = full.with_name('native-rpc-proof.json')
        if rpc.is_file():
            result['official_full']['native_rpc'] = {'receipt': str(rpc), 'sha256': sha(rpc), 'results': read(rpc)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--score-dynamic', action='store_true')
    args = parser.parse_args()
    campaign = read(SIGNATURE)
    arows, afrozen, agate, aerrors, evaluator = asyncio.run(collect_alpasim(campaign))
    nrows, nfrozen, ngate, nerrors = collect_navsafe(campaign)
    write(SNAPSHOT, {'snapshot_utc': datetime.now(timezone.utc).isoformat(), 'arms': BASELINE, 'scheduling_receipt_sha256': sha(SIGNATURE),
                     'alpasim': panel(arows, afrozen, agate, aerrors, lambda rows: alpa_scores(rows, evaluator),
                                      ALPA / 'paired-aggregate-v1/complete.json', args.score_dynamic),
                     'navsafe': panel(nrows, nfrozen, ngate, nerrors, nav_scores,
                                      NAV / 'paired-aggregate-v1/complete.json', args.score_dynamic)})
    print(SNAPSHOT)


if __name__ == '__main__':
    main()
