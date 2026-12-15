"""Freeze two complete updated actors and their own native baseline contexts."""
from b19_common import *
import argparse, copy, dataclasses

def weights(branch):
    setup('prepare/' + branch)
    import torch, numpy as np
    from model.recogdrive_diffusion_planner import GRPOConfig
    source = next(r for r in read(ROOT / 'manifests/BASE_SOURCES_V1.json')['branches'] if r['branch'] == branch)
    assert ref(source['actor_checkpoint']['path']) == source['actor_checkpoint']
    actor = torch.load(source['actor_checkpoint']['path'], map_location='cpu', weights_only=False)['actor']
    initial = read(B13 / 'stage4_v2/behavior_teacher/COMPLETE.json')
    original = torch.load(initial['weights']['path'], map_location='cpu', weights_only=False)
    assert set(actor) == set(original['state'])
    assert all(actor[k].shape == original['state'][k].shape for k in actor)
    assert 'feature_encoder.weight' in actor
    assert not torch.equal(actor['feature_encoder.weight'], original['state']['feature_encoder.weight'])
    cfg = copy.deepcopy(original['config'])
    cfg.grpo = False; cfg.tune_projector = True; cfg.tune_diffusion_model = True
    overrides = {k: v for k, v in dataclasses.asdict(GRPOConfig()).items()
                 if k not in ['metric_cache_path', 'reference_policy_checkpoint', 'scorer_config']}
    base = branch_root(branch); out = base / 'base'; out.mkdir(parents=True, exist_ok=True)
    weights = out / 'NATIVE_G.pt'; assert not weights.exists()
    torch.save(dict(state=actor, config=cfg, native_runtime_overrides=overrides,
                    source_actor=source['actor_checkpoint']), weights)
    payload = dict(status='READY_B19_OWN_POSTTRAINED_NATIVE_G', branch=branch, weights=ref(weights),
                   original_source=source, projector_updated_and_included=True,
                   original_VLM_unchanged=True, native_runtime_overrides=overrides,
                   state_parameters=sum(v.numel() for v in actor.values()))
    save(out / 'COMPLETE.json', payload)
    ctx = base / 'baseline_context'
    (ctx / 'scores').mkdir(parents=True, exist_ok=True)
    populations = {}
    meta = read(NV / 'resources/DATA.json')
    for row in source['prior_full_population_metrics']:
        pop = row['population']; receipt = read(row['source']['path'])
        assert ref(row['source']['path']) == row['source']
        assert receipt['exact_actual_policy_joint_EC'] and receipt['source_model'] == source['source_model']
        values = np.load(receipt['result']['path'])
        assert values.shape == (len(meta['indices'][pop]), 5) and np.isfinite(values).all()
        assert abs(float(values.mean()) - row['ePDMS']) < 1e-9
        folder = Path(row['source']['path']).parent
        link = ctx / 'scores' / pop; assert not link.exists() and not link.is_symlink()
        link.symlink_to(folder / 'metric/cases', target_is_directory=True)
        populations[pop] = dict(summary=row['source'], root=str(folder), scores=receipt['result'],
                                CSVs=receipt['CSVs'], indices=meta['indices'][pop])
    save(ctx / 'resources/MODEL.json', payload)
    save(out / 'BASELINE.json', dict(status='PASS_B19_REUSED_OWN_FULL_NATIVE_BASELINE',
         model=ref(out / 'COMPLETE.json'), populations=populations, cached_predictions_unchanged=True,
         fixed_neighbors_are_this_updated_Base=True))
    print('B19_OWN_G_EXPORTED', branch, flush=True)

def cases(branch):
    setup('failure_cohort/' + branch, 'v2')
    import numpy as np
    base = branch_root(branch)
    out = base / 'base'
    ctx = base / 'baseline_context'
    populations = read(base / 'base/BASELINE.json')['populations']
    meta = read(NV / 'resources/DATA.json')
    # Failure definition and all neighbor links come from this Base's actual full TRAIN S0.
    import pandas as pd
    from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping
    frame = pd.read_csv(populations['TRAIN']['CSVs'][0]['path'], float_precision='round_trip')
    assert set(frame['index']) == set(meta['indices']['TRAIN'])
    mapping = infer_start_adjacent_mapping(frame); following = {v: k for k, v in mapping.items()}
    failures = frame[frame['score'] < .7].sort_values('index')
    cases = []
    for row in failures.to_dict('records'):
        i = int(row['index']); case = dict(meta['rows'][i], population='TRAIN')
        # Original immutable metric cache; native raw records are read through this branch's context.
        case.update(cache=read(NV / f'results/TRAIN/case{i:06d}/COMPLETE.json')['cache'],
                    baseline_root=str(ctx / 'scores'), previous=mapping.get(case['token']),
                    following=following.get(case['token']), baseline_ePDMS_S0=float(row['score'] * 100))
        cases.append(case)
    rng = np.random.default_rng(20261113); rng.shuffle(cases)
    buckets = {}
    for c in cases: buckets.setdefault(c['session'], []).append(c)
    ordered = []
    while buckets:
        for session in list(buckets):
            ordered.append(buckets[session].pop())
            if not buckets[session]: del buckets[session]
    save(base / 'pairs/CASES.json', dict(status='READY_B19_OWN_TRAIN_S0_FAILURES', branch=branch,
         model=ref(out / 'COMPLETE.json'), baseline=ref(out / 'BASELINE.json'), scenes=len(ordered),
         cases=ordered, pilot_cases=ordered[:96], no_TEST_or_TUNE_fit=True,
         selection='Own updated Base TRAIN S0 official ePDMS<70; own fixed Base neighbors'))
    print('B19_BASE_AND_FAILURES_PREPARED', branch, len(ordered), flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--branch', required=True, choices=BRANCHES)
    p.add_argument('--action', choices=['weights', 'cases', 'all'], default='all')
    a = p.parse_args()
    if a.action == 'all':
        import subprocess
        for step in ['weights', 'cases']:
            subprocess.run([sys.executable, '-u', '-B', str(Path(__file__).resolve()),
                            '--branch', a.branch, '--action', step], check=True)
    else:
        globals()[a.action](a.branch)
