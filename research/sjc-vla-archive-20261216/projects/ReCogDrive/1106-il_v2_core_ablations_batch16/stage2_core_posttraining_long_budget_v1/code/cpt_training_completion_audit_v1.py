"""Audit a finished training course without claiming validation or selection."""
from cpt_common_v1 import *
import argparse


def run(exp, epochs):
    import numpy as np
    import torch
    cfg = read(ROOT / 'configs' / (exp + '.json'))
    assert epochs in ((20, 30) if cfg['kind'] == 'SFT' else (10,))
    updates = ([335, 670] if cfg['kind'] == 'GRPO' else []) + [1341 * i for i in range(1, epochs + 1)]
    run_dir = ROOT / 'runs' / exp / 'formal'
    final_path = ROOT / 'acceptance' / (exp + f'_TRAINING_{epochs}E_COMPLETE_V1.json')
    assert not final_path.exists()
    previous = 0
    rows = []
    totals = dict(updates=0, exposures=0, hard_origin=0, AMP_skipped_attempts=0)
    for update in updates:
        receipt = run_dir / f'U{update:08d}_COMPLETE.json'
        value = read(receipt)
        assert value['experiment'] == exp and value['world'] == 16
        assert not value['engineering_only'] and value['completed_updates'] == update
        assert value['initial_updates'] == previous
        assert value['actual_updates'] == update - previous
        assert value['config'] == ref(ROOT / 'configs' / (exp + '.json'))
        assert value['weights'] == ref(value['weights']['path'])
        ranks = value['rank_statistics']
        assert len(ranks) == 16 and {r['rank'] for r in ranks} == set(range(16))
        exposures = hard = skips = 0
        for rank in ranks:
            assert rank['effective_updates'] == update - previous
            data = np.load(rank['exposure_file']['path'], mmap_mode='r')
            assert rank['exposure_file'] == ref(rank['exposure_file']['path'])
            assert data.shape == (rank['exposures'], 3)
            assert np.isin(data[:, 1:], [0, 1]).all()
            assert int(data[:, 1].sum()) == rank['hard_origin']
            exposures += len(data)
            hard += rank['hard_origin']
            skips += rank['AMP_skipped_attempts']
        assert exposures == 64 * (update - previous)
        totals['updates'] += update - previous
        totals['exposures'] += exposures
        totals['hard_origin'] += hard
        totals['AMP_skipped_attempts'] += skips
        rows.append(dict(update=update, receipt=ref(receipt), exposures=exposures,
                         AMP_skipped_attempts=skips, peak_GiB=max(r['peak_GiB'] for r in ranks)))
        previous = update
    assert totals['updates'] == epochs * 1341
    assert totals['exposures'] == epochs * 1341 * 64
    assert totals['hard_origin'] == (totals['exposures'] // 2 if cfg['sampling'] == 'H50' else 0)
    endpoint = read(run_dir / f'U{previous:08d}_COMPLETE.json')
    state = torch.load(endpoint['weights']['path'], map_location='cpu', weights_only=False, mmap=True)
    required = {'actor', 'optimizer', 'scaler', 'rank_rng', 'config', 'world', 'completed_updates',
                'epoch_completed', 'next_epoch_offset', 'scheduler', 'sampling', 'formal_endpoint'}
    assert required <= state.keys()
    assert state['config'] == cfg and state['world'] == 16 and len(state['rank_rng']) == 16
    assert state['completed_updates'] == previous and state['epoch_completed'] == epochs
    assert state['next_epoch_offset'] == 0 and state['formal_endpoint']
    assert state['scheduler']['global_update'] == previous
    assert state['sampling']['deterministic_cursor'] == previous
    for rng in state['rank_rng']:
        assert {'torch', 'cuda', 'numpy', 'python'} <= rng.keys()
    steps = {int(s['step'].item() if hasattr(s['step'], 'item') else s['step'])
             for s in state['optimizer']['state'].values() if 'step' in s}
    assert steps == {previous}, steps
    result = dict(status='PASS_TRAINING_COURSE_ONLY_FULL_EVALUATION_STILL_REQUIRED', time=stamp(),
                  experiment=exp, epochs=epochs, totals=totals, endpoint=endpoint['weights'],
                  optimizer_steps=sorted(steps), rank_RNG_states=16, sampling_cursor=previous,
                  checkpoint_recovery_state_complete=True, rows=rows,
                  not_validation_selection_or_final_science_acceptance=True,
                  CPU_only_no_DLC_resources_used=True)
    save(final_path, result)
    print(json.dumps({k: v for k, v in result.items() if k not in {'rows', 'endpoint'}}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', required=True, choices=['S248', 'S249', 'S250', 'S251'])
    parser.add_argument('--epochs', type=int, required=True)
    args = parser.parse_args()
    run(args.experiment, args.epochs)
