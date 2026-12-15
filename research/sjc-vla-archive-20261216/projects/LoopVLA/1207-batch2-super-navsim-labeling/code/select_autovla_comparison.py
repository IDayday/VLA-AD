"""Select a fixed NAVTRAIN cohort for a same-token AutoVLA-D and Super audit."""
from collections import Counter
from hashlib import sha256
from itertools import zip_longest
import json
import os
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
INPUT = TASK / 'work/input'
PRIMARY = TASK / 'work/autovla-coc-comparison'
EXTENSION = PRIMARY / 'round-2'
ROUND = int(os.environ.get('AUTOVLA_COMPARISON_ROUND', '1'))
if ROUND not in (1, 2):
    raise ValueError(f'Unknown comparison round {ROUND}')
ROOT = PRIMARY if ROUND == 1 else EXTENSION
AUTO = TASK.parent.parent / 'Alpamayo/1210-edge-navsim-llm-only/stage2/data'
DATA = TASK.parent.parent / 'ReCogDrive/1102-navsim_v2_epdms_evaluation/resources/DATA.json'
SEED = f'super-autovla-navtrain-20261121-v{ROUND}'


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')


def order(row):
    return sha256(f"{SEED}:{row['token']}".encode()).digest()


def main():
    source = {}
    digest = sha256()
    with (AUTO / 'cot.jsonl').open('rb') as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            token = row['id']
            assert token not in source, token
            source[token] = json.loads(row['predict'])
    assert digest.hexdigest() == 'c798be78fdb28634d35005a680dc56c5eb854031a325bf6b5ffcfa062cef7188'
    data = read(DATA)
    overlap = {
        split: sum(data['rows'][index]['token'] in source for index in data['indices'][split])
        for split in ('TRAIN', 'TUNE', 'TEST')
    }
    assert len(source) == 103288 and overlap == {'TRAIN': 85813, 'TUNE': 17475, 'TEST': 0}
    edge_train = read(AUTO / 'train-coc.json')
    assert isinstance(edge_train, dict) and len(edge_train) == 84225
    candidates = sorted(
        (row for row in read(INPUT / 'manifest.json') if row['split'] == 'TRAIN'
         and row['status'] == 'ready' and row['token'] in edge_train and row['token'] in source),
        key=order,
    )
    initial_count = len(candidates)
    previous = {}
    if ROUND == 2:
        saved_manifest = PRIMARY / 'manifest.json'
        previous = {row['token']: row for row in read(saved_manifest)}
        assert len(previous) == 300
        assert sha256(saved_manifest.read_bytes()).hexdigest() == read(PRIMARY / 'review-accepted.json')['manifest_sha256']
        candidates = [row for row in candidates if row['token'] not in previous]
    selected = {row['token'] for row in candidates[:150]}
    groups = {'random': [row | {'stratum': 'random'} for row in candidates[:150]]}
    lane_changes = {'lane_change_left', 'lane_change_right'}
    lateral_or_braking = sorted(
        candidates, key=lambda row: source[row['token']]['meta_behaviour']['command'] not in lane_changes
    )
    priority = ('lane_change_or_brake', 'yield', 'vru', 'roadworks', 'left_turn', 'right_turn')
    for name in priority:
        groups[name] = []
    used_logs = set()
    for _ in range(25):
        for name in priority:
            for row in lateral_or_braking if name == 'lane_change_or_brake' else candidates:
                if row['token'] in selected or row['log_name'] in used_logs:
                    continue
                item = source[row['token']]
                cmd = item['meta_behaviour']['command']
                flags = item['critical_objects']
                matches = {
                    'lane_change_or_brake': cmd in lane_changes or item['meta_behaviour']['speed'] == 'decelerate',
                    'yield': cmd == 'yield',
                    'vru': any(flags.get(k) == 'yes' for k in ('conflicting_pedestrian', 'cyclist')),
                    'roadworks': any(flags.get(k) == 'yes' for k in ('construction', 'road_hazard')),
                    'left_turn': cmd == 'left_turn', 'right_turn': cmd == 'right_turn',
                }
                if matches[name]:
                    selected.add(row['token'])
                    used_logs.add(row['log_name'])
                    groups[name].append(row | {'stratum': name})
                    break
            else:
                raise ValueError(f'Stratum {name} could not fill its quota')
    roster = [row for batch in zip_longest(*groups.values()) for row in batch if row is not None]
    review_tokens = {row['token'] for name, rows in groups.items()
                     for row in rows[:12 if name == 'random' else 4]}
    review = 0
    for index, row in enumerate(roster, 1):
        row['paired_id'] = index + 300 * (ROUND - 1)
        if row['token'] in review_tokens:
            review += 1
            row['audit_id'] = review + 36 * (ROUND - 1)
    assert len(roster) == 300 and len(selected) == 300 and review == 36
    assert selected.isdisjoint(previous)
    ROOT.mkdir(parents=True, exist_ok=True)
    write(ROOT / 'manifest.json', roster)
    write(ROOT / 'autovla-labels.json', {r['token']: source[r['token']] for r in roster})
    receipt = {
        'seed': SEED, 'autovla_source_sha256': digest.hexdigest(), 'autovla_source_rows': len(source),
        'autovla_loopvla_overlap': overlap, 'edge_train_labels': len(edge_train),
        'eligible_train': initial_count, 'cohort': dict(Counter(r['stratum'] for r in roster)),
        'pose_sources': dict(Counter(r['trajectory_source'] for r in roster)),
        'audit': dict(Counter(r['stratum'] for r in roster if 'audit_id' in r)),
        'train_logs': len({r['log_name'] for r in roster}),
    }
    if ROUND == 2:
        receipt.update(round=ROUND, prior_tokens_excluded=len(previous), remaining_train_pool=len(candidates),
                       prior_manifest_sha256=sha256(saved_manifest.read_bytes()).hexdigest())
    write(ROOT / 'cohort.json', receipt)
    print(receipt, flush=True)


if __name__ == '__main__':
    main()
