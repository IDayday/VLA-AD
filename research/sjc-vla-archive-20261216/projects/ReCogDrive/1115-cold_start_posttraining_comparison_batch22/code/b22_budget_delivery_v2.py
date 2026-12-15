"""Independent budget freeze/evaluation lane. Never controls sufficient training.

Keeps the declared first-over checkpoint rule, original model/optimizer/RNG,
prescribed checkpoints and full-TUNE selection. No dependency on formal-job exit.
"""
from b22_common_v1 import *
import functools, subprocess
from b22_course_review_v7 import choose

POOL = Path('/mnt/workspace/compute-pool/pools/main')


@functools.lru_cache(maxsize=1)
def metadata():
    return read(ROOT/'manifests/DATA_V2.json')


def score_task(group,update):
    stem = group.lower().replace('-','_')+f'_formal_TUNE_U{update:08d}_scores_v1'
    mapping = read(ROOT/'resources/SUPERSEDED_TASKS_V6.json')['mapping']
    stem = mapping.get(stem,stem)
    if not (POOL/'tasks'/(stem+'.json')).exists():
        stem = next((v for v in [stem[:-2]+'v3',stem[:-2]+'v2',stem] if (POOL/'tasks'/(v+'.json')).exists()),None)
    return stem


def ready_prefix(group):
    points = sorted([read(p) for p in (ROOT/'runs'/group/'FORMAL_V1/formal/checkpoints').glob('*.json')],key=lambda r:r['completed_updates'])
    ready = []
    for p in points:
        u = p['completed_updates']
        infer = group.lower().replace('-','_')+f'_formal_TUNE_U{u:08d}_predictions_v1'
        score = score_task(group,u)
        if score is None:
            break  # Checkpoint publication may precede task declaration.
        ids = [infer,score]
        if not all((POOL/'results'/(i+'.json')).exists() for i in ids):
            break
        assert all(read(POOL/'results'/(i+'.json'))['status'] == 'COMPLETE' for i in ids)
        if not (ROOT/'evaluation'/group/f'FORMAL_U{u:08d}_TUNE/official_v2/COMPLETE.json').exists():
            break
        ready.append(p)
    return ready


def qualified_rows(group,qualification):
    import numpy as np
    q = read(qualification['path'])
    assert sha(qualification['path']) == qualification['sha256']
    assert not q['read_TUNE_scores'] and not q['read_TEST_scores']
    assert q['first_over_update'] is not None or (ROOT/'selection'/group/'FINAL_SELECTION_V1.json').exists()
    costs = [r['cumulative_construction_GPU_hours'] for r in q['points']]
    assert all(a <= b+1e-8 for a,b in zip(costs,costs[1:]))
    first = next((i for i,v in enumerate(costs) if v > q['budget_GPU_hours']),None)
    assert q['first_over_update'] == (q['points'][first]['update'] if first is not None else None)
    rows = []
    for j,p in enumerate(q['points']):
        assert p['eligible'] == (first is None or j <= first)
        if not p['eligible']:
            continue
        source = ROOT/'evaluation'/group/f"FORMAL_U{p['update']:08d}_TUNE/official_v2/COMPLETE.json"
        d = read(source)
        assert d['status'] == 'PASS_B22_FULL_OFFICIAL_V2_POLICY_SCORES' and d['population'] == 'TUNE' and d['scenes'] == 17475
        assert d['weights'] == p['weights'] and d['all_policy_neighbors_from_same_checkpoint_and_noise']
        a = np.load(d['scores']['path'])
        assert np.array_equal(a['indices'],np.asarray(metadata()['indices']['TUNE']))
        assert a['scores'].shape == (17475,5) and np.isfinite(a['scores']).all()
        assert abs(float(a['scores'].mean())-d['mean_ePDMS']) < 1e-9
        rows.append(dict(update=p['update'],ePDMS=d['mean_ePDMS'],weights=p['weights'],TUNE=ref(source),
            cumulative_construction_GPU_hours=p['cumulative_construction_GPU_hours']))
    cfg = read(ROOT/'configs'/group/'FORMAL_V1.json')
    end = rows[-1]['update']
    expected = {u for u in set(cfg['checkpoints'])|set(range(cfg['updates_per_epoch'],end+1,cfg['updates_per_epoch'])) if u <= end}
    assert expected == {r['update'] for r in rows}
    return q,rows


def freeze_if_ready(group,event):
    budget = ROOT/'selection'/group/'BUDGET_REPRESENTATIVE_V1.json'
    if not budget.exists():
        if not (ROOT/'configs'/group/'FORMAL_V1.json').exists():
            return
        ready = ready_prefix(group)
        if not ready:
            return
        end = ready[-1]['completed_updates']
        qualification = ROOT/'selection'/group/'budget_prefix_costs'/f'THROUGH_U{end:08d}.json'
        if not qualification.exists():
            subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b22_budget_eligibility_v9.py'),'--group',group,'--output',str(qualification)],check=True)
        q = read(qualification)
        if q['first_over_update'] is None:
            return
        q,rows = qualified_rows(group,ref(qualification))
        save(budget,dict(status='FROZEN_B22_BUDGET_TUNE_REPRESENTATIVE',time=stamp(),group=group,
            selected=choose(rows),best_updated=choose(rows,False),qualification=ref(qualification),TEST_used=False,
            search_cost_excluded_but_separately_reported=True,
            independent_budget_delivery_before_sufficient_course=True,
            no_sufficient_training_exit_or_stop_decision_dependency=True))
        event('B22_BUDGET_MODEL_FROZEN_WITHOUT_WAITING_SUFFICIENT',ref(budget))
    acceptance = ROOT/'acceptance'/group/'BUDGET_FREEZE_ACCEPTANCE_V1.json'
    if acceptance.exists():
        return
    d = read(budget)
    assert d['status'] == 'FROZEN_B22_BUDGET_TUNE_REPRESENTATIVE' and not d['TEST_used']
    q,rows = qualified_rows(group,d['qualification'])
    seen = set()
    for key,include_E0 in [('selected',True),('best_updated',False)]:
        expected = choose(rows,include_E0)
        assert all(expected[k] == d[key].get(k) for k in ['update','ePDMS','weights'])
        if d[key].get('weights') and d[key]['weights']['sha256'] not in seen:
            assert sha(d[key]['weights']['path']) == d[key]['weights']['sha256']
            seen.add(d[key]['weights']['sha256'])
    edge = next((p for p in q['points'] if p['first_over_boundary']),q['points'][-1])
    save(acceptance,dict(status='PASS_B22_INDEPENDENT_BUDGET_FREEZE_FULL_TUNE_AND_WEIGHT_SHA',time=stamp(),group=group,
        selection=ref(budget),qualification=d['qualification'],eligible_TUNE_points=len(rows),
        all_prescribed_TUNE_through_budget_edge_accepted=True,
        actual_paid_budget_prefix_GPU_hours=edge['cumulative_construction_GPU_hours'],
        reference_budget_GPU_hours=q['budget_GPU_hours'],first_over_update=q['first_over_update'],
        overrun_percent=max(0.,100*(edge['cumulative_construction_GPU_hours']/q['budget_GPU_hours']-1)),
        selection_by_TUNE_only=True,no_updated_policy_TEST_read=True,
        sufficient_course_is_not_an_evaluation_dependency=True,
        no_training_code_checkpoint_schedule_or_optimizer_changed=True))
    event('B22_BUDGET_FREEZE_INDEPENDENTLY_ACCEPTED',ref(acceptance))


def enqueue_terminal(group,submit,event):
    budget = ROOT/'selection'/group/'BUDGET_REPRESENTATIVE_V1.json'
    accepted = ROOT/'acceptance'/group/'BUDGET_FREEZE_ACCEPTANCE_V1.json'
    if not accepted.exists():
        return
    d = read(budget)
    models = {}
    for role in ['selected','best_updated']:
        row = d[role]
        if row.get('weights'):
            models.setdefault(row['weights']['sha256'],dict(weights=row['weights'],update=row['update'],roles=[]))['roles'].append('budget_'+role)
    if not models:
        return
    slug = group.lower().replace('-','_')
    cache_id = slug+'_TEST_raw_conditions_v2'
    cache_files = [ROOT/'code'/n for n in ['b22_test_cache_v3.py','b22_common_v1.py','b22_original_v3.py']]
    cache_files += [budget,accepted,ROOT/'manifests/ORIGINAL_MODELS_V1.json',ROOT/'manifests/DATA_V2.json',ROOT/'acceptance/COLD_CONCURRENCY_DSW_V1.json']
    submit(cache_id,16,160,512,-65,[],['{python}','-u','-B',ROOT/'code/b22_test_cache_v3.py','pool','--group',group,'--scope','TEST_v2'],cache_files)
    for fingerprint,row in models.items():
        for pop in ['TEST','TRAIN']:
            name = 'FINAL_'+fingerprint[:12]+'_'+pop
            spec = ROOT/'configs/evaluation'/group/(name+'.json')
            if not spec.exists():
                save(spec,dict(population=pop,indices=metadata()['indices'][pop],weights=row['weights'],update=row['update'],
                    roles=row['roles'],frozen_selection=ref(budget),budget_only_freeze_before_sufficient=True,
                    no_TEST_control_of_model_selection=True))
            else:
                prior = read(spec)
                assert prior['population'] == pop and prior['weights'] == row['weights'] and prior['indices'] == metadata()['indices'][pop]
            infer = slug+'_'+pop+'_terminal_'+fingerprint[:12]+'_predictions_v1'
            score = slug+'_'+pop+'_terminal_'+fingerprint[:12]+'_scores_v2'
            files = [ROOT/'code'/n for n in ['b22_common_v1.py','b22_original_v3.py','b22_model_v1.py','b22_v2_cpu_v1.py','b22_evaluate_v1.py','b22_score_v3.py']]
            files += [spec,budget,accepted,ROOT/'manifests/DATA_V2.json',ROOT/'manifests/NEIGHBORS_V1.json']
            old = (ROOT/'resources/submissions'/(infer+'.json')).exists()
            submit(infer,16,128,256,-60,[cache_id] if pop == 'TEST' else [],
                ['{python}','-u','-B',ROOT/'code/b22_evaluate_v1.py','pool','--group',group,'--name',name,
                 '--spec',spec,'--processes','4','--cache-scope','TEST_v2' if pop == 'TEST' else 'formal'],files)
            submit(score,0,14,96,-64 if pop == 'TEST' else -63,[infer],
                ['{python}','-u','-B',ROOT/'code/b22_score_v3.py','--group',group,'--name',name,'--workers','13'],files)
            if not old:
                event('B22_BUDGET_TERMINAL_HIGH_PRIORITY_SUBMITTED',dict(group=group,population=pop,inference=infer,scoring=score,
                    no_dependency_on_running_formal_training=True,selected_weights=row['weights']))


def accept_ready_scores(group,event):
    from b22_final_score_audit_v1 import baseline,population_result
    budget = ROOT/'selection'/group/'BUDGET_REPRESENTATIVE_V1.json'
    if not (ROOT/'acceptance'/group/'BUDGET_FREEZE_ACCEPTANCE_V1.json').exists():
        return
    if (ROOT/'acceptance'/group/'BUDGET_SCORES_V1.json').exists():
        return
    selected = read(budget)
    need = []
    for role in ['selected','best_updated']:
        row = selected[role]
        if row.get('weights'):
            for pop in ['TEST','TRAIN']:
                path = ROOT/'evaluation'/group/('FINAL_'+row['weights']['sha256'][:12]+'_'+pop)/'official_v2/COMPLETE.json'
                if not path.exists():
                    need.append(pop)
    if 'TEST' in need:
        return
    complete = not need
    target = ROOT/'acceptance'/group/('BUDGET_SCORES_V1.json' if complete else 'BUDGET_TEST_V1.json')
    if target.exists():
        return
    final_source = ROOT/'acceptance'/group/'FINAL_SCORES_V1.json'
    prior = read(final_source) if final_source.exists() else None
    pops = ['TRAIN','TUNE','TEST'] if complete else ['TUNE','TEST']
    common = None if prior else {p:baseline(p,metadata()) for p in pops}
    rows = []
    for role in ['selected','best_updated']:
        r = selected[role]
        if prior:
            old = next(v for v in prior['rows'] if v['role'] == 'budget_'+role)
            assert old['weights'] == r.get('weights') and old['update'] == r['update']
            metrics = [m for m in old['metrics'] if m['population'] in pops]
        else:
            metrics = [population_result(pop,r,group,metadata(),common[pop]) for pop in pops]
        assert abs(next(m['ePDMS'] for m in metrics if m['population'] == 'TUNE')-r['ePDMS']) < 1e-8
        rows.append(dict(role='budget_'+role,update=r['update'],weights=r.get('weights'),metrics=metrics,
            public_E0_fallback=not bool(r.get('weights'))))
    save(target,dict(status='PASS_B22_INDEPENDENT_BUDGET_ALL_POPULATIONS' if complete else 'PASS_B22_INDEPENDENT_BUDGET_TEST_TUNE_TRAIN_PENDING',
        time=stamp(),group=group,rows=rows,selection=ref(budget),TRAIN_complete=complete,
        sufficient_training_not_a_dependency=True,no_TEST_control_of_training_selection=True,
        reused_prior_full_acceptance=ref(final_source) if prior else None,
        costs_construction_prefix_in_budget_freeze_acceptance=True,terminal_and_search_separate=True))
    event('B22_BUDGET_ALL_POPULATIONS_ACCEPTED' if complete else 'B22_BUDGET_TEST_ACCEPTED_WITH_TRAIN_CONTINUING',ref(target))
