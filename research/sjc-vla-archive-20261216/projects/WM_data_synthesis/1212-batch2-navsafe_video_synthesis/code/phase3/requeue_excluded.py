"""Checkpoint the paused shard and requeue the campaign with node-local admission."""
import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

from batch_edits import check_episode, freeze
from budget import register
from checkpoint_resume import no_generation
from common import REC, ROOT, TASK, digest, emit, lines, read, save_json
from render_episode import run_episode, verify_camera
from admit_requeued import EXCLUDED, MARKER

sys.path.insert(0, '/mnt/workspace/compute-pool')
from poollib.common import Pool, read as public_read, sha, stamp
from poollib.queue import submit as public_submit

DEPLOY = ROOT / 'dlc-run'
POOL = Path('/mnt/workspace/compute-pool/pools/main')


def checkpoint(node, dest):
    run = Path(node['run'])
    state = read(run / 'pause/state.json')
    if state['status'] != 'PAUSED_GROUP_EMPTY' or state['task'] != node['id']:
        raise ValueError('The original render task has not stopped')
    finished = defaultdict(list)
    pending, saved, verified = [], [], []
    partial = defaultdict(list)
    for episode in lines(node['manifest']):
        sample = episode['sample_id']
        base = Path(episode.get('resume_run', node['run']))
        rendered = base / 'rendered'
        work = base / 'episodes' / sample
        available = []
        for camera in episode['cameras']:
            key = camera['sample_id']
            receipt = rendered / (key + '.json')
            if receipt.is_file():
                proof = read(receipt)
                available.append((camera, proof))
                saved.append(dict(sample_id=sample, camera=key, run=str(base),
                                  video_sha256=proof['video_sha256'],
                                  manifest_sha256=proof['manifest_sha256']))
        if len(available) == len(episode['cameras']):
            if not (work / 'complete.json').is_file():
                run_episode(episode, rendered, 1212, 30, no_generation)
            finished[str(base)].append(episode)
            verified.append((episode, base))
        else:
            row = deepcopy(episode)
            row.pop('resume_run', None)
            if available:
                row['resume_run'] = str(base)
                partial[base].append(sample)
                for camera, proof in available:
                    key = camera['sample_id']
                    matches = [p for p in work.glob('*.jsonl')
                               if digest(p) == proof['manifest_sha256']]
                    if not matches:
                        raise ValueError('Missing saved camera manifest for ' + key)
                    verify_camera(rendered, key, digest(matches[0]), 1212, 30)
            pending.append(row)

    def verify(item):
        episode, base = item
        check_episode(episode, base, dict(seed=1212, steps=30))

    with ThreadPoolExecutor(4) as executor:
        list(executor.map(verify, verified))
    for base, samples in partial.items():
        permit = base / 'pause/continuation.json'
        if permit.exists():
            prior = read(permit)['sample_ids']
            if any(prior.count(sample) != 1 for sample in samples):
                raise ValueError('Previously saved camera is not authorized for resume')
        else:
            save_json(permit, dict(sample_ids=samples, checkpoint=str(dest / 'checkpoint.json')))
    completed_nodes = []
    for index, (base, rows) in enumerate(finished.items()):
        manifest = dest / f'completed-source-{index:02d}.jsonl'
        freeze(manifest, rows)
        completed_nodes.append(dict(id=f'{node["id"]}-saved{index}', run=base,
                                    manifest=str(manifest), sha256=digest(manifest),
                                    episodes=len(rows), cameras=camera_count(rows)))
    if sum(n['episodes'] for n in completed_nodes) + len(pending) != node['episodes']:
        raise ValueError('Paused shard coverage changed')
    pending_by_id = {e['sample_id']: e for e in pending}
    saved_keys = {r['camera'] for r in saved}
    early = run / 'pause/early-release.json'
    interrupted = read(early)['ranks'] if early.exists() else []
    interrupted += [dict(camera=r['target']) for r in state['stopped'] if r.get('forced')]
    retries = {}
    for row in interrupted:
        key = row['camera']
        if key in saved_keys:
            continue
        sample = key.split('--')[0]
        camera = next(c for c in pending_by_id[sample]['cameras'] if c['sample_id'] == key)
        retries.setdefault(sample, {})[key] = camera
    attempts = [dict(sample_id=sample, cameras=list(cameras.values()))
                for sample, cameras in retries.items()]
    emit(dest / 'saved-cameras.jsonl', saved)
    emit(dest / 'interrupted-cameras.jsonl', attempts)
    result = dict(status='SAVED', task=node['id'], node=state['node'], completed=len(verified),
                  remaining=len(pending), saved_cameras=len(saved), missing_cameras=node['cameras']-len(saved),
                  partial_cases=sum(map(len, partial.values())),
                  interrupted_cameras=sum(len(r['cameras']) for r in attempts))
    save_json(dest / 'checkpoint.json', result)
    return completed_nodes, pending, result


def camera_count(rows):
    return sum(len(r['cameras']) for r in rows)


def prepare(dest):
    before = read(dest / 'before.json')
    oldroot = Path(before['oldroot'])
    old = read(oldroot / 'plan.json')
    pool = Pool(POOL)
    first, second = old['nodes']
    outcome = public_read(POOL / 'results' / (first['id'] + '.json'))
    if outcome['status'] not in {'FAILED', 'COMPLETE', 'LOST'}:
        raise ValueError('Original task has no terminal result')
    for ident in before['qa']['ids'] + [second['id']]:
        if (POOL / 'claims' / ident).exists() or (POOL / 'tasks' / (ident + '.json')).exists():
            raise ValueError('Old queued task was not withdrawn cleanly: ' + ident)
    completed, remaining, receipt = checkpoint(first, dest)
    plan = deepcopy(old)
    plan['nodes'] = []
    replacement_sources = {}
    for i, (node, rows) in enumerate(zip(old['nodes'], (remaining, list(lines(second['manifest']))))):
        name = f'node-{i:03d}'
        manifest = dest / (name + '.jsonl')
        freeze(manifest, rows)
        replacement = dict(node, id=node['id']+'-move'+dest.name.rsplit('-', 1)[-1],
                           run=str(dest / name), manifest=str(manifest), sha256=digest(manifest),
                           episodes=len(rows), cameras=camera_count(rows))
        changes = {node['manifest']: replacement['manifest'], node['run']: replacement['run'],
                   node['sha256']: replacement['sha256']}
        replacement['worker_argv'] = [changes.get(arg, arg) for arg in node['worker_argv']]
        replacement.pop('pool_argv', None)
        replacement.pop('rank_loads', None)
        plan['nodes'].append(replacement)
        replacement_sources[node['id']] = (completed if i == 0 else []) + [replacement]
    plan.update(episodes=sum(n['episodes'] for n in plan['nodes']),
                cameras=sum(n['cameras'] for n in plan['nodes']),
                missing_cameras=[receipt['missing_cameras'], old['missing_cameras'][1]],
                excluded_nodes=sorted(EXCLUDED), admission_path=str(MARKER), previous_plan=str(oldroot / 'plan.json'))
    full = read(oldroot / 'collect.json')
    quality_plans = []
    for file in read(oldroot / 'quality-plans.json'):
        quality_plans.append(read(Path(file)))
    for coverage in [full, *quality_plans]:
        coverage['nodes'] = [new for node in coverage['nodes']
                             for new in replacement_sources.get(node['id'], [node])]
        ids = [e['sample_id'] for n in coverage['nodes'] for e in lines(n['manifest'])]
        if len(ids) != len(set(ids)) or len(ids) != coverage['episodes']:
            raise ValueError('Duplicate or missing cases in downstream coverage')
        if sum(n['cameras'] for n in coverage['nodes']) != coverage['cameras']:
            raise ValueError('Camera coverage changed')
    save_json(dest / 'collect.json', full)
    quality_paths = []
    for i, coverage in enumerate(quality_plans):
        path = dest / f'qa-plan-{i:02d}.json'
        save_json(path, coverage)
        quality_paths.append(str(path))
    save_json(dest / 'quality-plans.json', quality_paths)
    save_json(dest / 'plan.json', plan)
    print('SAVED', receipt)
    print('PREPARED', [(n['episodes'], n['id']) for n in plan['nodes']], plan['missing_cameras'])


def submit(dest):
    before = read(dest / 'before.json')
    oldroot = Path(before['oldroot'])
    old = read(oldroot / 'plan.json')
    plan = read(dest / 'plan.json')
    admitted = read(dest / 'admission-summary.json')
    if set(admitted['excluded']) != EXCLUDED or set(admitted['admitted']) & EXCLUDED or not admitted['admitted']:
        raise ValueError('Node admission was not confirmed')
    pool = Pool(POOL)
    attempts = list(lines(dest / 'interrupted-cameras.jsonl'))
    if attempts:
        register(plan['nodes'][0]['id'] + '-retry', 'reserve', attempts,
                 '换节点后续跑，仅登记少量尚未落盘的中断镜头。')

    def publish(old_id, new_id, argv, paths, after):
        old_spec = before['specs'][old_id]
        resources = old_spec['resources']
        for path, saved_hash in old_spec['code_files'].items():
            if sha(pool.resolve(path)) != saved_hash:
                raise ValueError('Queued code changed: ' + path)
        file = POOL / 'tasks' / (new_id + '.json')
        required = list(dict.fromkeys([*paths, str(MARKER)]))
        if not file.exists():
            public_submit(pool, argv, resources['cpus'], resources['memory_gb'], gpus=resources['gpus'],
                          ident=new_id, group=old_spec['group'], priority=old_spec['priority'],
                          cwd=old_spec['cwd'], environment=old_spec['environment'], after=after,
                          requires_status=old_spec['requires_status'], labels=old_spec['labels'],
                          required_paths=required, code_files=list(old_spec['code_files']),
                          exclusive=old_spec['exclusive'], stall_seconds=old_spec['stall_seconds'],
                          timeout_seconds=old_spec['timeout_seconds'], allow_idle_fill=old_spec['allow_idle_fill'])
        spec = public_read(file)
        if (spec['priority'], spec['resources'], spec['after'], spec['required_paths']) != (
                old_spec['priority'], resources, after, required):
            raise ValueError('Replacement queue spec differs')
        save_json(dest / 'submissions' / file.name, spec)
        print('SUBMITTED', new_id, resources, after, flush=True)

    gpu_ids = []
    for source, node in zip(old['nodes'], plan['nodes']):
        spec = before['specs'][source['id']]
        paths = [pool.portable(node['manifest']) if pool.resolve(p) == source['manifest'] else p
                 for p in spec['required_paths']]
        publish(source['id'], node['id'], node['worker_argv'], paths, spec['after'])
        gpu_ids.append(node['id'])
    qa_ids = []
    for source, ident in zip(before['qa']['ids'], gpu_ids):
        spec = before['specs'][source]
        qa_id = ident + '-cpu-qa'
        publish(source, qa_id, spec['argv'], spec['required_paths'], [ident])
        qa_ids.append(qa_id)
    save_json(dest / 'quality-tasks.json', dict(before['qa'], ids=qa_ids, after=gpu_ids))
    # The existing CPU entry resolves quality-plans.json beside this pointer.
    schedule = dict(before['schedule'], status='REQUEUED_NODE_EXCLUSIONS', queue_state='SUBMITTED',
                    formal_plan=str(dest / 'plan.json'), formal=[n['episodes'] for n in plan['nodes']],
                    formal_cameras=[n['cameras'] for n in plan['nodes']], missing_cameras=plan['missing_cameras'],
                    remaining=plan['episodes'], ids=gpu_ids, previous_checkpoint=str(dest / 'checkpoint.json'),
                    collection=str(dest / 'collect.json'), excluded_nodes=sorted(EXCLUDED),
                    authorized_nodes=admitted['admitted'], submitted=True)
    save_json(DEPLOY / 'schedule.json', schedule)
    save_json(dest / 'schedule.json', schedule)
    save_json(dest / 'submitted.json', dict(status='SUBMITTED', time=stamp(), gpu_ids=gpu_ids,
                                           qa_ids=qa_ids, priority=plan['priority'],
                                           admitted=admitted['admitted'], excluded=sorted(EXCLUDED)))
    (DEPLOY / 'latest-low-path.txt').write_text(str(dest) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'submit'])
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    (prepare if args.action == 'prepare' else submit)(args.destination.resolve())
