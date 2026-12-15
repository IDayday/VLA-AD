"""CPU-only completed-segment audit: exact sampling, LR, all ranks and actual updates.

No score is opened, no checkpoint is selected, and no production task is changed.
"""
from b22_common_v1 import *
import argparse, contextlib, math
from b22_schedule_v2 import batches, lr_factor

POOL = Path('/mnt/workspace/compute-pool/pools/main')


def audit(group):
    meta = read(ROOT/'manifests/DATA_V2.json')
    allowed = set(meta['indices']['TRAIN'])
    hard = read(ROOT/'cold_start'/group/'hard_mining_v2/COMPLETE.json')['hard'] if group.endswith('BAL') else None
    hard_set = set(hard or [])
    for folder in sorted((ROOT/'runs'/group/'FORMAL_V1/formal/attempts').glob('*')):
        source = folder/'COMPLETE.json'
        if not source.exists():
            continue
        task = folder.name
        target = ROOT/'acceptance'/group/'formal_segments'/(task+'.json')
        if target.exists():
            continue
        outcome = read(POOL/'results'/(task+'.json'))
        assert outcome['status'] == 'COMPLETE'
        definition = read(POOL/'tasks'/(task+'.json'))
        args = definition['argv']
        extension = read(args[args.index('--extension-spec')+1]) if '--extension-spec' in args else None
        d = read(source)
        init = read(folder/'INITIALIZATION.json')
        cfg = read(ROOT/'configs'/group/'FORMAL_V1.json')
        assert init['config'] == cfg and not cfg['search_only'] and cfg['seed'] == 20261027
        start, end = d['starting_update'], d['completed_updates']
        assert init['inherited'] == start and d['world'] == 16 and len(d['ranks']) == 16
        assert len({r['physical_device'] for r in d['ranks']}) == 16
        assert init['manifest']['trainable_parameters'] == 33739011
        if group.endswith('NAT'):
            assert not (ROOT/'cold_start'/group/'formal/rank000/Base_S0.npy').exists()
        if cfg['kind'] == 'GRPO':
            assert init['reference_fixed_original_IL']
        if extension:
            assert extension['configuration'] == ref(ROOT/'configs'/group/'FORMAL_V1.json')
            assert extension['preserve_optimizer_RNG_sampling'] and not extension['TEST_used']
        valid = padding = hard_count = losses = retries = 0
        unique = set()
        per_rank_valid = [0]*16
        per_rank_padding = [0]*16
        cache_epoch = None
        initial_lr = cfg['initial_lr']
        with contextlib.ExitStack() as stack:
            exposure = [stack.enter_context((folder/f'rank{rank:02d}_EXPOSURE.jsonl').open()) for rank in range(16)]
            traces = [stack.enter_context((folder/f'rank{rank:02d}_UPDATES.jsonl').open()) for rank in range(16)]
            for u in range(start+1, end+1):
                epoch, offset = divmod(u-1, cfg['updates_per_epoch'])
                if epoch != cache_epoch:
                    batch_cache = batches(cfg, meta, epoch, hard)
                    cache_epoch = epoch
                expected = batch_cache[offset]
                factor = lr_factor(cfg, u-1)
                if extension:
                    match = [b for b in extension['blocks'] if b['start_update'] <= u-1 < b['end_update']]
                    assert len(match) == 1
                    factor = match[0]['initial_LR_multiple']
                for rank in range(16):
                    e = json.loads(next(exposure[rank]))
                    t = json.loads(next(traces[rank]))
                    assert e['update'] == t['update'] == u
                    slots = list(range(rank, 64, 16))
                    expected_ids = [expected['indices'][j] for j in slots]
                    expected_valid = [j < expected['valid_count'] for j in slots]
                    assert e['indices'] == expected_ids and e['valid'] == expected_valid
                    assert set(e['indices']) <= allowed
                    assert math.isclose(t['lr'], initial_lr*factor, rel_tol=1e-12, abs_tol=1e-18)
                    assert math.isfinite(t['gradient']) and len(t['details']) == 4
                    retries += t['AMP_retries']
                    for index, keep, part in zip(e['indices'], e['valid'], t['details']):
                        assert part['valid'] == keep and math.isfinite(part['loss'])
                        losses += 1
                        if keep:
                            valid += 1
                            per_rank_valid[rank] += 1
                            unique.add(index)
                            hard_count += int(index in hard_set)
                        else:
                            padding += 1
                            per_rank_padding[rank] += 1
            assert all(f.readline() == '' for f in exposure+traces)
        for rank, row in enumerate(d['ranks']):
            assert row['rank'] == rank and row['actual_updates'] == end-start
            assert row['completed_updates'] == end and row['frozen_modules_verified']
            assert row['valid_scene_exposures'] == per_rank_valid[rank]
            assert row['padded_scene_exposures'] == per_rank_padding[rank]
            assert len(row['updates']) == end-start
            assert all(math.isfinite(q['gradient']) for q in row['updates'])
        assert valid+padding == (end-start)*64
        save(target, dict(status='PASS_B22_FORMAL_SEGMENT_ALL_RANK_EXACT_SAMPLING_LR_AND_UPDATES',
            time=stamp(), group=group, task=task, source=ref(source), initialization=ref(folder/'INITIALIZATION.json'),
            actual_devices=16, start_update=start, end_update=end, actual_updates=end-start,
            valid_exposures=valid, padding_exposures=padding, unique_TRAIN_scenes=len(unique),
            hard_exposures=hard_count if hard is not None else None,
            finite_loss_records=losses, rank_update_AMP_retry_sum=retries,
            exact_predeclared_sampling_cursor_and_LR=True, TEST_and_TUNE_scores_read=False,
            no_selection_or_cost_delivery_claim=True))
        print('FORMAL_SEGMENT_ALL_RANK_AUDIT_PASS', group, task, end-start, valid, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', required=True, choices=GROUPS)
    audit(parser.parse_args().group)
