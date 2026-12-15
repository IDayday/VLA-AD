"""Read-only reconstruction of all eight accepted native training lineages.

The earlier native aggregate starts its original six courses at segment02.
Recover segment00/01 from public receipts rather than estimating their costs.
Writes only a new VLM-stage analysis receipt; does not alter native assets.
"""
from vp_common_v2 import *
from collections import defaultdict

POOL = Path('/mnt/workspace/compute-pool/pools/main')
EXPERIMENTS = ('S219', 'S220', 'S221', 'S221_S10', 'S222', 'S222_H25', 'S223', 'S224')
TRAINERS = {'native_train_v4.py', 'native_train_v5.py'}


def arg(argv, key, default=None):
    return argv[argv.index(key) + 1] if key in argv else default


def checked_ref(source):
    assert sha(source['path']) == source['sha256'], source
    return read(source['path'])


def totals(rows):
    return dict(tasks=len(rows), allocated_GPU_hours=sum(x['allocated_GPU_hours'] for x in rows),
                reserved_CPU_hours=sum(x['reserved_CPU_hours'] for x in rows),
                reserved_host_memory_GiB_hours=sum(x['reserved_host_memory_GiB_hours'] for x in rows),
                summed_task_seconds=sum(x['seconds'] for x in rows))


def collect():
    rows = []
    for path in sorted((POOL / 'tasks').glob('b16_*.json')):
        task = read(path)
        if task.get('group') != 'b16_native_posttraining_v1':
            continue
        ident, argv = task['id'], task['argv']
        start_path, end_path = POOL / 'claims' / ident / 'STARTED.json', POOL / 'results' / (ident + '.json')
        if not start_path.exists() or not end_path.exists():
            continue
        begin, end = read(start_path), read(end_path)
        assert begin['task'] == end['task'] == ident
        seconds = (datetime.datetime.fromisoformat(end['time']) - datetime.datetime.fromisoformat(begin['time'])).total_seconds()
        assert seconds >= 0
        script = next((Path(x).name for x in argv if str(x).endswith('.py')), 'other')
        resource = task['resources']
        rows.append(dict(task=ident, experiment=arg(argv, '--experiment'), script=script,
            scope=arg(argv, '--scope', 'formal'), segment=int(arg(argv, '--segment', '0')),
            case_limit=int(arg(argv, '--case-limit', '0')), population=arg(argv, '--population'),
            mode=argv[argv.index(script) + 1] if script in argv else None,
            argv=argv, status=end['status'], node=end.get('node'), start=begin['time'], end=end['time'],
            seconds=seconds, allocated_GPUs=resource['gpus'], reserved_CPUs=resource['cpus'],
            allocated_GPU_hours=seconds * resource['gpus'] / 3600,
            reserved_CPU_hours=seconds * resource['cpus'] / 3600,
            reserved_host_memory_GiB_hours=seconds * resource['memory_gb'] / 3600,
            source_spec=ref(path), source_start=ref(start_path), source_exit=ref(end_path)))
    return rows


def main():
    tasks = collect()
    indexed = defaultdict(list)
    for task in tasks:
        if task['script'] in TRAINERS and task['status'] == 'COMPLETE':
            indexed[task['experiment'], task['scope'], task['segment']].append(task)
    models = []
    selected_ids = set()
    for exp in EXPERIMENTS:
        full_path = NATIVE / 'acceptance' / (exp + '_FULL_ACCEPTANCE_V1.json')
        full = read(full_path)
        assert full['status'] == 'PASS_NATIVE_UPDATED_MODEL_FULL_TRAIN_TUNE_TEST'
        selection = checked_ref(full['selection'])
        assert selection['status'] == 'FROZEN_NATIVE_UPDATED_CHECKPOINT_BY_FULL_TUNE'
        assert not selection['decision_uses_TEST']
        model_source = checked_ref(full['source_model'])
        scope = Path(full['source_model']['path']).parents[1].name
        course_path = NATIVE / 'manifests' / (exp + '_COURSE_V1.json')
        course = read(course_path)
        segments = []
        for point in selection['curves']:
            segment = int(point['segment'])
            matches = indexed[exp, scope, segment]
            assert len(matches) == 1, (exp, scope, segment, matches)
            task = matches[0]
            path = NATIVE / 'runs' / exp / scope / f'segment{segment:02d}' / 'COMPLETE.json'
            d = read(path)
            assert d['world'] == 16 and not d['engineering_only'] and d['all_rank_weights_equal']
            assert d['actual_updates'] == d['attempted_updates'] == course['segment_steps']
            assert d['completed_updates'] == (segment + 1) * course['segment_steps']
            ranks = [read(path.parent / f'rank{i:02d}_FINAL.json') for i in range(16)]
            assert len({r['digest'] for r in ranks}) == 1
            assert all(r['actual_updates'] == d['actual_updates'] for r in ranks)
            exposure = {domain: sum(r['domain_exposure'][domain] for r in ranks) for domain in d['domain_exposure']}
            assert exposure == d['domain_exposure']
            assert sum(exposure.values()) == course['global_batch'] * d['actual_updates']
            selected_ids.add(task['task'])
            segments.append(dict(segment=segment, successful_optimizer_updates=d['actual_updates'],
                domain_exposure=exposure, training_loop_rank0_seconds=d['seconds'],
                peak_rank0_allocated_GiB=d['peak_GiB'], task=task, training_source=ref(path)))
        assert [s['segment'] for s in segments] == list(range(len(segments)))
        assert model_source['segment'] == selection['selected_segment'] == full['selected_segment']
        initialization_path = NATIVE / 'runs' / exp / scope / 'segment00' / 'INITIALIZATION.json'
        initialization = read(initialization_path)

        def horizon(ss):
            domains = {domain: sum(s['domain_exposure'].get(domain, 0) for s in ss)
                       for domain in ('REAL', 'SYNTHETIC')}
            return dict(**totals([s['task'] for s in ss]), segments=len(ss),
                successful_optimizer_updates=sum(s['successful_optimizer_updates'] for s in ss),
                sampled_scene_exposure=sum(domains.values()), domain_exposure=domains,
                peak_recorded_rank0_allocated_GiB=max(s['peak_rank0_allocated_GiB'] for s in ss),
                summed_rank0_training_loop_seconds=sum(s['training_loop_rank0_seconds'] for s in ss))

        evaluations = {}
        for population in ('TRAIN', 'TUNE', 'TEST'):
            ev = [t for t in tasks if t['experiment'] == exp and t['status'] == 'COMPLETE'
                  and t['script'].startswith('native_evaluate') and t['population'] == population
                  and t['case_limit'] == 0 and t['scope'] == 'formal']
            evaluations[population] = totals(ev)
        models.append(dict(experiment=exp, kind=course['kind'], strategy=course['strategy'], seed=SEED,
            scope=scope, selected_segment=full['selected_segment'], trainable_parameters=initialization['trainable_parameters'],
            selected_training_prefix=horizon([s for s in segments if s['segment'] <= full['selected_segment']]),
            complete_selection_course=horizon(segments), recorded_complete_policy_evaluation=evaluations,
            segments=segments, source_acceptance=ref(full_path), source_selection=full['selection'],
            initialization=ref(initialization_path), course=ref(course_path)))
    old_path = NATIVE / 'analysis' / 'NATIVE_PUBLIC_RESOURCE_COST_V1.json'
    old = read(old_path)
    old_ids = {r['task'] for r in old['rows'] if r['category'] == 'formal_parameter_updates'}
    recovered = [t for t in tasks if t['task'] in selected_ids - old_ids]
    assert len(recovered) == 12 and all(t['segment'] in (0, 1) for t in recovered)
    other = [t for t in tasks if t['task'] not in selected_ids]
    save(ROOT / 'analysis' / 'NATIVE_PER_RECIPE_COSTS_V1.json', dict(
        status='PASS_EIGHT_NATIVE_PER_RECIPE_PUBLIC_COST_RECONSTRUCTION', time=stamp(), models=models,
        recovered_initial_training_tasks=recovered, recovered_initial_training_cost=totals(recovered),
        old_aggregate_retained_unchanged=ref(old_path), all_complete_lineage_training=totals([t for t in tasks if t['task'] in selected_ids]),
        all_other_completed_or_failed_tasks=totals(other), all_other_task_records=other,
        scope_notes=[
            'Resource reservations from exact public start and exit receipts; not measured GPU compute utilization or monetary charges.',
            'A selected prefix is reconstructed retrospectively; the complete course and full TUNE evaluations were required for selection.',
            'Peak GPU memory is the saved rank0 maximum, not a proven maximum across all16 ranks; host actual peak was not recorded.',
            'Scene exposure includes every sampled or repeated scene; native SFT uses85824 draws per segment, not85813 unique scenes.',
            'GRPO scene exposure is distinct from its group8 rollout count; do not compare update counts alone with SFT.',
            'Frozen VLM output caches, data, original IL pretraining and reward caches are reused, not rebuilt for these models.',
            'Full workflow offline GT, bank and candidate feedback costs are required separately for the repair method.',
            'Discarded and failed attempts remain separate; no proportional allocation of a mixed-purpose historical task.',
            'Nonresearch GPU fill is outside this native group and is never included as training cost.'
        ]))
    print('EIGHT_NATIVE_PER_RECIPE_COSTS_ACCEPTED', json.dumps({m['experiment']: {
        'prefix_GPU_hours': m['selected_training_prefix']['allocated_GPU_hours'],
        'complete_GPU_hours': m['complete_selection_course']['allocated_GPU_hours']}
        for m in models}), flush=True)


if __name__ == '__main__':
    main()
