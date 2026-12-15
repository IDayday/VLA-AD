"""Report the source-frozen NavSafe pair and the native expert at complete scene-group boundaries."""

from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from local_c4_entry import ARMS
from navsafe_expert_comparison import EXPERT_NAMES, LOCAL, LOCAL_NAMES, ROOT, TARGET
from navsafe_runner import actions, read, sha, write


POLICY, HARD = ARMS
EXPERT = 'expert'
PROGRESS = ROOT / 'local-native-progress.json'


def ready_episodes(root, name, arm, roster, frozen):
    episodes = {}
    for case in roster:
        proof = root / name / 'episodes' / case / arm / 'accepted.json'
        if not proof.is_file():
            continue
        event = read(proof)
        if (event['arm'], event['token'], event['freeze_sha256']) != (arm, case, frozen):
            raise ValueError(f'Unexpected matched NavSafe episode: {proof}')
        raw = Path(event['run']).resolve()
        if raw.parent != proof.parent.resolve():
            raise ValueError(f'Native trajectory provenance changed: {proof}')
        information = raw / ('navsafe_metrics.json' if event['state'] == 'SCORED' else 'event_outcome.json')
        if event['state'] not in ('SCORED', 'UNSCORABLE_EVENT_NOT_MET') or sha(information) != event['metric_sha256']:
            raise ValueError(f'Unexpected original NavSafe score or event exclusion: {proof}')
        if event['observed'] != actions(raw, False):
            raise ValueError(f'Observed NavSafe plan inputs or native handoff changed: {proof}')
        episodes[case] = event
    return episodes


def pair_summary(tables, left, right, roster, completed):
    a, b = tables[left], tables[right]
    matches = sorted(a.keys() & b.keys())
    if any(a[scene]['observed']['first'] != b[scene]['observed']['first'] for scene in matches):
        raise ValueError(f'First controlled observations differ for {left}/{right}')
    result = {'paired_verified': len(matches), 'scheduled': len(roster), 'scenes': matches,
              'exact_group_ready': completed and len(matches) == len(roster),
              'single_only': {left: len(a.keys() - b.keys()), right: len(b.keys() - a.keys())}}
    if result['exact_group_ready']:
        paired = [(a[case]['score'], b[case]['score']) for case in matches if a[case]['score'] is not None and b[case]['score'] is not None]
        delta = [m-n for m, n in paired]
        result['native_complete_group'] = {'paired_scores': len(paired),
             'means': {arm: mean(row[i] for row in paired) if paired else None for i, arm in enumerate((left, right))},
             'paired_delta': mean(delta) if delta else None, 'improved': sum(v > 0 for v in delta),
             'regressed': sum(v < 0 for v in delta), 'tied': sum(v == 0 for v in delta)}
    return result


def main():
    source, local = [read(folder / 'freeze.json') for folder in (ROOT, LOCAL)]
    if {k: v for k, v in source.items() if k != 'frozen_weights'} != {k: v for k, v in local.items() if k != 'frozen_weights'}:
        raise ValueError('All live paired comparisons require the same NavSafe physical execution and source roster')
    schedule = read(ROOT / 'balanced-schedule.json')['layouts']['4']['shards']
    groups = [source['gate_tokens'], *schedule]
    hashes = {folder: sha(folder / 'freeze.json') for folder in (LOCAL, ROOT)}
    output = {}
    for i, (roster, local_name, expert_name) in enumerate(zip(groups, LOCAL_NAMES, EXPERT_NAMES, strict=True)):
        tables = {arm: ready_episodes(LOCAL, local_name, arm, roster, hashes[LOCAL]) for arm in ARMS}
        tables[EXPERT] = ready_episodes(ROOT, expert_name, EXPERT, roster, hashes[ROOT])
        local_done, expert_done = (LOCAL / local_name / 'accepted.json').is_file(), (ROOT / expert_name / 'accepted.json').is_file()
        output['frozen_gate' if i == 0 else f'balanced_{i-1:02}'] = {
            'source': {'local': str(LOCAL / local_name), 'expert': str(ROOT / expert_name)},
            'arm_counts': {arm: len(rows) for arm, rows in tables.items()},
            'same_menu_control': pair_summary(tables, POLICY, HARD, roster, local_done),
            'raw_expert_control': pair_summary(tables, POLICY, EXPERT, roster, local_done and expert_done)}
    result = {'snapshot_utc': datetime.now(timezone.utc).isoformat(), 'expected_scenes': 280, 'groups': output,
              'paired_hard_count': sum(row['same_menu_control']['paired_verified'] for row in output.values()),
              'paired_native_expert_count': sum(row['raw_expert_control']['paired_verified'] for row in output.values()),
              'scientific_rule': 'Scores reported after the entire frozen group is native-verified. Final publication thresholds require the 280-scene aggregate.'}
    complete = TARGET / 'complete.json'
    if complete.is_file():
        result['official_final'] = {'path': str(complete), 'sha256': sha(complete), 'results': read(complete)}
    write(PROGRESS, result)
    print(PROGRESS)


if __name__ == '__main__':
    main()
