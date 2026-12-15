"""Verify and publish the official NAVSIM CoC archives as a single team asset."""
from collections import Counter
import json
import os
from pathlib import Path
import tempfile

from official_navtrain_autolabel import (
    LOG_SHA, QUEUE, RUN, archived_results, check_scope, official_scope, validate_backfill,
)
from train_autolabel import digest, read, utc_now, validate_label, write, write_jsonl

AUTO_STAGE = Path('/mnt/workspace/Alpamayo/1210-edge-navsim-llm-only/stage2')
AUTO_SOURCE = AUTO_STAGE / 'data/cot.jsonl'
DEST = Path('/mnt/data/navsim/annotations')
ALIAS = Path('/mnt/data_and_weight')
SHARED = ALIAS / 'Public_Space/navsim/annotations'
AUTO = Path('AutoVLA-D/cot.jsonl')
SUPER = Path('Alpamayo2-Super')
LABELS = {split: SUPER / f'{split}-labels.jsonl' for split in ('train', 'val')}
EXCEPTIONS = SUPER / 'exceptions.jsonl'
FILES = set(LABELS.values()) | {AUTO, EXCEPTIONS, Path('README.md'), Path('coverage.json')}
FIELDS = (
    'token', 'log_name', 'frame_index', 'trajectory_source', 'coc', 'raw_text', 'seed',
    'generation_attempts', 'conditioning', 'camera_ids', 'camera_paths_by_frame',
)


def project_alias(path):
    return ALIAS / 'WM_Group/sjc_workspace' / path.relative_to('/mnt/workspace')


def rows(path):
    with path.open('rb') as stream:
        for line in stream:
            yield json.loads(line)


def label_record(label, split):
    result = {'split': split}
    result.update((field, label[field]) for field in FIELDS)
    if seed_offset := label.get('seed_offset'):
        result['seed_offset'] = seed_offset
    return result


def failure_cause(record):
    reason = record['error']
    if 'no causal trace' in reason and 'did not contain a JSON object' in reason:
        return 'no_json_object_or_causal_trace'
    if 'did not contain a JSON object' in reason:
        return 'no_json_object'
    if 'no causal trace' in reason:
        return 'no_causal_trace'
    return record['error_type']


def exception_record(row, split, status, reason):
    return {'token': row['token'], 'split': split, 'log_name': row['log_name'],
            'frame_index': row['frame_index'], 'status': status, 'reason': reason}


def inference(scope):
    result = read(RUN / 'INFERENCE_ACCEPTED.json')
    pool = read(QUEUE / 'results' / f"{result['task_id']}.json")
    output = RUN / 'backfill.jsonl'
    if (pool['status'] != 'COMPLETE' or pool['returncode'] != 0
            or result['status'] not in ('PASS', 'COMPLETE_WITH_FAILURES')
            or result['scope_sha256'] != digest(RUN / 'scope.json')
            or result['archive_sha256'] != digest(output) or result['total'] != scope['pending']):
        raise ValueError('The backfill has no valid completed inference receipt')
    return result, output


def build(root, roster, splits):
    scope = check_scope()
    result, output = inference(scope)
    previous = read(RUN / 'previous-failures.json')
    planned = {r['token']: r for lane in read(RUN / 'lanes.json') for r in lane}
    if len(planned) != scope['pending'] or {t for t, row in planned.items() if row['retry_previous']} != previous.keys():
        raise ValueError('Backfill scope does not match the prior failures')
    (root / AUTO.parent).mkdir()
    (root / SUPER).mkdir()
    source_sha = read(AUTO_STAGE / 'records/annotations-accepted.json')['source_sha256']
    if digest(AUTO_SOURCE) != source_sha:
        raise ValueError('AutoVLA-D original changed')
    os.link(project_alias(AUTO_SOURCE), project_alias(root / AUTO))
    if (root / AUTO).stat().st_ino != AUTO_SOURCE.stat().st_ino:
        raise ValueError('The AutoVLA-D hardlink does not share the source inode')
    seen = set()
    stats = {s: Counter(total=0, labeled=0, failed=0, missing_input=0, reused=0,
                        new_success=0, retry_success=0, retry_attempted=0) for s in LABELS}
    exceptions = []
    attempted = set()
    backfill_failures = 0

    def emit(files, label, origin):
        t = label['token']
        if t in seen or roster[t]['status'] != 'ready':
            raise ValueError(f'Duplicate or unready Super token {t}')
        seen.add(t)
        split = splits[t]
        files[split].write(json.dumps(label_record(label, split), ensure_ascii=False, allow_nan=False) + '\n')
        stats[split].update(('labeled', origin))

    with (root / LABELS['train']).open('w') as train, (root / LABELS['val']).open('w') as val:
        files = {'train': train, 'val': val}
        prior_failed = {}
        for error, label in archived_results():
            t = label['token']
            if error:
                if t in prior_failed:
                    raise ValueError(f'Duplicate original failure {t}')
                prior_failed[t] = label
                continue
            if t in planned:
                raise ValueError(f'The backfill targets an already accepted label {t}')
            validate_label(label, roster[t])
            emit(files, label, 'reused')
        if prior_failed != previous:
            raise ValueError('Historical generation failures changed before publication')
        for record in rows(output):
            t = record['token']
            row = planned[t]
            if t in attempted:
                raise ValueError(f'Duplicate backfill token {t}')
            attempted.add(t)
            split = splits[t]
            retry = row['retry_previous']
            stats[split]['retry_attempted'] += retry
            if 'error' in record:
                if t in seen:
                    raise ValueError(f'Backfill failure overlaps a label: {t}')
                seen.add(t)
                exception = exception_record(row, split, 'generation_failed', failure_cause(record))
                if retry:
                    exception['retry_seed_offset'] = 3
                    exception['previous_reason'] = failure_cause(previous[t])
                exceptions.append(exception)
                stats[split]['failed'] += 1
                backfill_failures += 1
            else:
                validate_backfill(record, row)
                emit(files, record, 'retry_success' if retry else 'new_success')
    if attempted != planned.keys() or backfill_failures != result['failed']:
        raise ValueError('Backfill coverage differs from the completed receipt')
    for t, row in roster.items():
        split = splits[t]
        stats[split]['total'] += 1
        if row['status'] != 'ready':
            if t in seen:
                raise ValueError(f'Missing input overlaps a generated result: {t}')
            seen.add(t)
            exceptions.append(exception_record(row, split, 'missing_input', row['status']))
            stats[split]['missing_input'] += 1
    if seen != roster.keys():
        raise ValueError('Super records and exceptions do not cover all official tokens')
    for split, count in stats.items():
        if (count['total'] != count['labeled'] + count['failed'] + count['missing_input']
                or count['reused'] != scope['counts'][split]['reuse']
                or count['retry_attempted'] != scope['counts'][split]['previous_failure']
                or count['missing_input'] != scope['counts'][split]['missing_input']):
            raise ValueError(f'Official {split} totals do not balance')
    write_jsonl(root / EXCEPTIONS, sorted(exceptions, key=lambda r: (r['split'], r['token'])))
    hashes = {str(name): digest(root / name) for name in (AUTO, *LABELS.values(), EXCEPTIONS)}
    if hashes[str(AUTO)] != source_sha:
        raise ValueError('Staged AutoVLA-D release checksum changed')
    write(root / 'coverage.json', {
        'dataset': 'NAVSIM navtrain', 'official_devkit': ['v1.1', 'v2.2'],
        'official_scene_filter_sha256': scope['official_scene_filter_sha256'], 'official_log_split_sha256': LOG_SHA,
        'auto_vla_d': {'total': len(roster), 'train': stats['train']['total'], 'val': stats['val']['total']},
        'alpamayo2_super': stats, 'sha256': hashes,
    })
    (root / 'README.md').write_text('''# NAVSIM navtrain CoC 标注

切分沿用 NAVSIM v1.1/v2.2 的 `navtrain` 场景过滤和官方日志名单，训练 85,109 条，验证 18,179 条。[官方日志名单](https://github.com/autonomousvision/navsim/blob/v2.2/navsim/planning/script/config/training/default_train_val_test_log_split.yaml)

- [AutoVLA-D 原始标注](AutoVLA-D/cot.jsonl)是一份 103,288 条的发布文件。用 `id` 关联场景 token，通过日志名单确定切分。[发布来源](https://github.com/ShivaTeam/AutoVLA-D#release)
- Alpamayo 2 Super [训练标注](Alpamayo2-Super/train-labels.jsonl)和[验证标注](Alpamayo2-Super/val-labels.jsonl)均按 `token` 对齐。每条包含原文 `raw_text`、四字段 `coc`、轨迹来源和生成种子。使用官方 Auto-labeling，以真实 6.4 秒未来轨迹作条件。历史生成失败重试使用顺延的逐场景种子。
- [例外清单](Alpamayo2-Super/exceptions.jsonl)记录缺输入和生成失败的 token 与原因。[覆盖回执](coverage.json)记录两切分计数和文件 SHA-256。
''')
    return result


def verify(root, roster, splits):
    receipt = read(root / 'coverage.json')
    if receipt['official_log_split_sha256'] != LOG_SHA or receipt['dataset'] != 'NAVSIM navtrain':
        raise ValueError('Publication does not identify the official NAVTRAIN split')
    files = {p.relative_to(root) for p in root.rglob('*') if p.is_file() or p.is_symlink()}
    if files != FILES or any((root / p).is_symlink() for p in files):
        raise ValueError(f'Publication file list differs: {files ^ FILES}')
    for path, checksum in receipt['sha256'].items():
        if digest(root / path) != checksum:
            raise ValueError(f'Published checksum changed: {path}')

    auto = set()
    for record in rows(root / AUTO):
        token = record['id']
        if token in auto or token not in roster:
            raise ValueError(f'Unexpected original AutoVLA-D token {token}')
        auto.add(token)
    if auto != roster.keys():
        raise ValueError('AutoVLA-D original coverage differs from the official scene filter')
    seen = set()
    counts = {s: Counter() for s in LABELS}
    for s, name in LABELS.items():
        for row in rows(root / name):
            token = row['token']
            source = roster[token]
            if (splits[token] != s or row['split'] != s or token in seen or not row['coc']['chain_of_causation']
                    or not row['raw_text'] or row['conditioning']['future_trajectory_steps'] != 64
                    or row['frame_index'] != source['frame_index'] or row['log_name'] != source['log_name']
                    or row['trajectory_source'] != source['trajectory_source']
                    or any(not camera.startswith('/mnt/data/navsim/') for frame in row['camera_paths_by_frame']
                           for camera in frame)):
                raise ValueError(f'Invalid official Super label {token}')
            seen.add(token)
            counts[s]['labeled'] += 1
    for row in rows(root / EXCEPTIONS):
        t = row['token']
        s = row['split']
        status = row['status']
        if t in seen or splits[t] != s or (status == 'missing_input') != (roster[t]['status'] != 'ready'):
            raise ValueError(f'Invalid published exception {t}')
        if status not in ('missing_input', 'generation_failed'):
            raise ValueError(f'Unknown exception status for {t}')
        counts[s]['missing_input' if status == 'missing_input' else 'failed'] += 1
        seen.add(t)
    if seen != roster.keys():
        raise ValueError('Published labels and exceptions have missing official tokens')
    for s, stats in counts.items():
        for field in ('labeled', 'missing_input', 'failed'):
            if stats[field] != receipt['alpamayo2_super'][s][field]:
                raise ValueError(f'Official {s} {field} count changed')
    return receipt


def publish():
    roster, splits = official_scope()
    if not DEST.exists():
        if SHARED.exists():
            raise ValueError(f'Team destination aliases disagree: {DEST} and {SHARED}')
        with tempfile.TemporaryDirectory(prefix='publication-', dir=RUN) as path:
            stage = Path(path)
            inference_receipt = build(stage, roster, splits)
            receipt = verify(stage, roster, splits)
            for item in stage.rglob('*'):
                item.chmod(0o755 if item.is_dir() else 0o644)
            stage.chmod(0o755)
            if SHARED.exists():
                raise ValueError('The team location became occupied during staging')
            os.rename(project_alias(stage), SHARED)
    else:
        inference_receipt = read(RUN / 'INFERENCE_ACCEPTED.json')
        receipt = read(DEST / 'coverage.json')
    if verify(DEST, roster, splits) != receipt:
        raise ValueError('Live team acceptance receipt differs from the staged one')
    target = DEST / AUTO
    if AUTO_SOURCE.is_symlink():
        if AUTO_SOURCE.resolve(strict=True) != target:
            raise ValueError('Original path already points elsewhere')
    else:
        if (target.stat().st_ino != AUTO_SOURCE.stat().st_ino
                or digest(AUTO_SOURCE) != receipt['sha256'][str(AUTO)]):
            raise ValueError('AutoVLA-D migration does not refer to the original file')
        with tempfile.TemporaryDirectory(prefix='.autovla-link-', dir=AUTO_SOURCE.parent) as tmp:
            link = Path(tmp) / AUTO_SOURCE.name
            link.symlink_to(target)
            os.replace(link, AUTO_SOURCE)
    if (not AUTO_SOURCE.is_symlink() or AUTO_SOURCE.resolve(strict=True) != target
            or digest(AUTO_SOURCE) != receipt['sha256'][str(AUTO)]):
        raise ValueError('Failed to verify the legacy AutoVLA-D path')
    write(RUN / 'PUBLISHED.json', {
        'status': 'PASS', 'time': utc_now(), 'path': str(DEST), 'old_autovla_link': str(AUTO_SOURCE),
        'autovla_file_links': target.stat().st_nlink, 'inference': inference_receipt,
        'coverage': receipt, 'files': sorted(map(str, FILES)),
    })
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    publish()
