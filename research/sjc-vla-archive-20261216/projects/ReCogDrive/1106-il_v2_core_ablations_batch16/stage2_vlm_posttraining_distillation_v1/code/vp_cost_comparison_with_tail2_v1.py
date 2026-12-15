"""Per-recipe resource-time accounting; no proportional split of shared jobs.

CPU-only, own task records only. Prefix is the selected checkpoint's training
history; completed includes training subsequently used to establish selection.
Neither is a counterfactual optimally early-stopped training budget.
"""
from vp_common_v2 import *
import argparse, collections

POOL = Path('/mnt/workspace/compute-pool/pools/main')
TRAIN_SCRIPTS = {'vp_train_v3.py', 'vp_train_calibration_v1.py', 'vp_train_tail_v1.py', 'vp_train_tail2_v1.py'}

def argument(argv, name, default=None):
    return argv[argv.index(name)+1] if name in argv else default

def collect_tasks():
    ids = {p.stem for p in (ROOT/'resources/submissions').glob('*.json')}
    for row in read(ROOT/'resources/FIRST_REAL16_TASKS_V1.json'):
        ids.update([row['task'], row['accept_task']])
    rows = []
    for ident in sorted(ids):
        start = POOL/'claims'/ident/'STARTED.json'
        end = POOL/'results'/(ident+'.json')
        if not start.exists() or not end.exists():
            continue
        a, b = read(start), read(end)
        specpath = POOL/'tasks'/(ident+'.json')
        spec = read(specpath)
        assert spec['group'] == GROUP and a['task'] == b['task'] == ident
        argv = spec['argv']
        script = next((Path(x).name for x in argv if x.endswith('.py') and Path(x).name.startswith('vp_')), 'other')
        seconds = (datetime.datetime.fromisoformat(b['time'])-datetime.datetime.fromisoformat(a['time'])).total_seconds()
        assert seconds >= 0
        pop = argument(argv, '--population')
        mode = 'gpu_pool' if 'gpu_pool' in argv else 'metric' if 'metric' in argv else 'merge' if 'merge' in argv else None
        if b['status'] != 'COMPLETE':
            category = 'failed_engineering_attempt'
        elif script in TRAIN_SCRIPTS and 'pool' in argv and '--scope' not in argv:
            category = 'formal_parameter_training'
        elif script.startswith('vp_evaluate') and '--case-limit' not in argv:
            assert pop in ['TRAIN', 'TUNE', 'TEST'] and mode
            category = 'ordinary_'+pop+'_'+mode
        elif script.startswith('vp_prefix'):
            category = 'reusable_frozen_input_cache_and_acceptance'
        elif 'minifit' in script:
            category = 'TRAIN_only_fit_diagnosis'
        elif 'deployment' in script:
            category = 'deployment_measurement'
        elif script.startswith('vp_diagnostic'):
            category = 'teacher_error_diagnosis'
        else:
            category = 'engineering_gates_acceptance_or_analysis'
        res = spec['resources']
        rows.append(dict(task=ident, experiment=argument(argv, '--experiment'), script=script,
            segment=int(argument(argv, '--segment')) if '--segment' in argv else None,
            population=pop, mode=mode, category=category, status=b['status'], node=b.get('node'),
            start=a['time'], end=b['time'], seconds=seconds, allocated_GPUs=res['gpus'], reserved_CPUs=res['cpus'],
            allocated_GPU_hours=seconds*res['gpus']/3600, reserved_CPU_hours=seconds*res['cpus']/3600,
            task_spec=ref(specpath), start_source=ref(start), exit_source=ref(end)))
    return rows

def total(rows):
    return dict(tasks=len(rows), allocated_GPU_hours=sum(r['allocated_GPU_hours'] for r in rows),
        reserved_CPU_hours=sum(r['reserved_CPU_hours'] for r in rows), summed_task_seconds=sum(r['seconds'] for r in rows))

def model_cost(exp, tasks):
    cfg = read(ROOT/'configs'/f'{exp}.json')
    full = read(ROOT/'acceptance'/f'{exp}_FULL_V1.json')
    sel = read(ROOT/'selection'/exp/'BEST_TUNE.json')
    assert full['status'] == 'PASS_VLM_POSTTRAINING_FULL_SELECTED_MODEL' and sel['status'] == 'COMPLETE_TUNE_SELECTED'
    own = [r for r in tasks if r['experiment'] == exp]
    formals = [r for r in own if r['category'] == 'formal_parameter_training']
    assert len(formals) == len(sel['rows'])
    seen = set(); segments = []
    for point in sel['rows']:
        s = point['segment']; assert s not in seen; seen.add(s)
        rows = [r for r in formals if r['segment'] == s]; assert len(rows) == 1
        source = ROOT/'runs'/exp/'formal'/f'segment{s:02d}/COMPLETE.json'
        d = read(source); assert d['world'] == 16 and not d['engineering_only']
        ranks = d['rank_statistics']; assert len(ranks) == 16 and {r['rank'] for r in ranks} == set(range(16))
        assert all(r['actual_updates'] == d['steps'] for r in ranks)
        exposure = sum(r['exposure']['total'] for r in ranks)
        assert exposure == d['steps']*cfg['global_batch']
        segments.append(dict(segment=s, successful_updates=d['steps'], exposure=exposure,
            completed_updates=d['completed_updates'], task=rows[0], training_source=ref(source),
            loop_worker_hours=sum(r['seconds'] for r in ranks)/3600,
            loop_worker_seconds_min=min(r['seconds'] for r in ranks), loop_worker_seconds_max=max(r['seconds'] for r in ranks),
            peak_allocated_GiB=max(r['peak_GiB'] for r in ranks)))
    selected = [s for s in segments if s['segment'] <= sel['best']['segment']]
    def horizon(ss):
        return dict(**total([s['task'] for s in ss]), successful_optimizer_updates=sum(s['successful_updates'] for s in ss),
            exposures=sum(s['exposure'] for s in ss), loop_worker_hours=sum(s['loop_worker_hours'] for s in ss),
            peak_allocated_GiB=max(s['peak_allocated_GiB'] for s in ss))
    evaluations = {pop: {mode: total([r for r in own if r['population'] == pop and r['category'] == 'ordinary_'+pop+'_'+mode])
                        for mode in ['gpu_pool', 'metric', 'merge']}
                   for pop in ['TRAIN', 'TUNE', 'TEST']}
    init = read(ROOT/'runs'/exp/'formal/segment00/INITIALIZATION.json')['manifest']
    return dict(experiment=exp, family=cfg['family'], sampling=cfg['sampling'], kind=cfg['kind'],
        teacher_library_required=cfg['expert_teacher_only'], trainable_parameters=init['trainable_parameters'],
        selected_segment=sel['best']['segment'], selected_training_prefix=horizon(selected), completed_course=horizon(segments),
        evaluation=evaluations, segments=segments,
        other_completed_or_failed_own_task_cost=total([r for r in own if r['category'] != 'formal_parameter_training' and not r['category'].startswith('ordinary_')]),
        TRAIN=full['populations']['TRAIN']['ePDMS'], TUNE=full['populations']['TUNE']['ePDMS'], TEST=full['populations']['TEST']['ePDMS'],
        acceptance=ref(ROOT/'acceptance'/f'{exp}_FULL_V1.json'), selection=ref(ROOT/'selection'/exp/'BEST_TUNE.json'),
        full_method_construction_not_included_in_marginal_training=bool(cfg['expert_teacher_only']))

def main():
    p = argparse.ArgumentParser(); p.add_argument('--scope', default='formal'); p.add_argument('--experiments', nargs='*'); a = p.parse_args()
    experiments = [f'S{i}' for i in range(226,244)]
    for cp in sorted((ROOT/'resources/conditional_models').glob('*_ACTIVATED.json')):
        exp=read(cp)['experiment']
        if exp not in experiments: experiments.append(exp)
    if a.experiments:
        assert a.scope != 'formal' and set(a.experiments).issubset(experiments)
        experiments = a.experiments
    tasks = collect_tasks(); rows = [model_cost(exp, tasks) for exp in experiments]
    mainpath = ROOT/'analysis/MAIN_WORKFLOW_COST_RECONSTRUCTION_V1.json'; maincost = read(mainpath)
    assert maincost['status'] == 'PASS_TRACEABLE_MAIN_RECIPE_COST_COMPONENTS_WITH_SHARED_SCOPE_LIMITS'
    mainhours = maincost['learning_A3_plus_F_allocated_GPU_hours']
    for row in rows:
        row['marginal_training_GPUh_over_main_A3F_GPUh'] = row['completed_course']['allocated_GPU_hours']/mainhours
    grouped = collections.defaultdict(list)
    for row in tasks: grouped[row['category']].append(row)
    nativepath = NATIVE/'analysis/NATIVE_PUBLIC_RESOURCE_COST_V1.json'
    d = dict(status='PASS_PER_RECIPE_TRAINING_AND_SHARED_WORKFLOW_COSTS' if a.scope == 'formal' else 'PREFLIGHT_PER_RECIPE_COSTS_NOT_FINAL',
        time=stamp(), model_count=len(rows), rows=rows, all_own_task_rows=tasks, accounting_code=ref(Path(__file__).resolve()), second_finite_tail_training_explicitly_accounted=True,
        all_exploration_totals_by_category={k:total(v) for k,v in grouped.items()},
        main_recipe_cost_source=ref(mainpath), main_A3F_parameter_training_allocated_GPU_hours=mainhours,
        main_shared_mixed_scope_total_is_not_single_dose_cold_cost=True,
        native_head_control_cost_source=ref(nativepath),
        units_and_limits=[
            'Allocated accelerator-hours and reserved CPU-hours are task resource-time, not utilization or currency billing.',
            'All rank training-loop clocks are also recorded; they exclude model preparation and are not added to task resource-time.',
            'CPU scoring rows use reserved process-slot time; actual CPU core utilization was not recorded.',
            'Each model training includes every completed formal segment, even after its selected checkpoint.',
            'Selected prefix is historical training time up to that checkpoint, not an optimally early-stopped recipe cost.',
            'Validation generation/scoring, final TRAIN/TEST, diagnostics, engineering and shared cache construction are separate.',
            'Teacher distillation marginal student training is not standalone: teacher construction/feedback is a dependency.',
            'Main feedback recorded two strengths and all populations in shared jobs; no unsupported proportional allocation.',
            'Official IL/DrivoR pretraining and pre-existing frozen caches are reused and not charged as newly trained assets.',
            'Different GPUs, datasets, algorithms, batches and stopping courses prohibit an equal-compute claim.',
            'Sum of parallel task seconds is work, not elapsed calendar completion time.',
            'Do not compare a single main recipe against the total20 configuration exploration budget.'
        ], accelerator_identity_source=ref(ROOT/'acceptance/S228_REAL16_V2.json'),
        no_training_or_task_protocol_mutations=True)
    dest = ROOT/'analysis'/('VLM_PER_RECIPE_COST_COMPARISON_V1.json' if a.scope == 'formal' else f'COST_PREFLIGHT_{a.scope}.json')
    save(dest,d)
    print(json.dumps(dict(path=str(dest), models=len(rows), main_A3F_GPUh=mainhours,
        rows=[dict(experiment=r['experiment'], selected_GPUh=r['selected_training_prefix']['allocated_GPU_hours'],
            completed_GPUh=r['completed_course']['allocated_GPU_hours'], peakGiB=r['completed_course']['peak_allocated_GiB']) for r in rows]),ensure_ascii=False),flush=True)

if __name__ == '__main__': main()
