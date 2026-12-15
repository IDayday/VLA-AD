"""One-shot CPU content audit after five minutes of an actual A/F course."""
from b21_common_v1 import *
import argparse
import math


def main(group, stage):
    import numpy as np
    declaration = read(ROOT / 'resources/A_PREDICTION_AND_F_FORMAL_DAG_V1.json')
    item = next(v for v in declaration['groups'] if v['group'] == group)
    cfg = read(item['config']['path'])
    assert ref(item['config']['path']) == item['config']
    started = read(POOL / 'claims' / item[stage] / 'STARTED.json')
    elapsed = (datetime.datetime.now(datetime.timezone.utc) -
               datetime.datetime.fromisoformat(started['time'])).total_seconds()
    course = Path(cfg['workflow_root']) / ('runs' if stage == 'A' else 'scorers') / cfg['name'] / 'formal/B21_COST_AND_COURSE_ACCEPTANCE.json'
    assert elapsed >= 300 or course.exists(), ('Run at five minutes or after an already finished short course', elapsed)
    assert len(started['allocation']['devices']) == 16
    output = ROOT / 'engineering/first_formal_training_v1' / f'{group}_{stage}.json'
    assert not output.exists()
    wf = Path(cfg['workflow_root'])
    folder = wf / ('runs' if stage == 'A' else 'scorers') / cfg['name'] / 'formal'
    feedback = read(cfg['feedback'])
    assert feedback['only_TRAIN']
    meta = read(NV / 'resources/DATA.json')
    assert np.array_equal(np.load(feedback['indices']), np.asarray(meta['indices']['TRAIN']))
    sources = [ref(item['config']['path']), ref(cfg['feedback'])]
    if stage == 'A':
        teacher = read(cfg['behavior_teacher'])
        arrays = np.load(teacher['teacher_final']['path'])
        ids = arrays['indices']
        assert len(ids) == 32768 and set(ids) <= set(meta['indices']['TRAIN'])
        assert arrays['final_states'].shape == (32768, 33, 8, 3)
        assert cfg['course'] == 'DIRECT3' and cfg['K'] == 32 and cfg['lambda_fixed'] == 1
        seen = []
        for rank in range(16):
            path = folder / f'epoch1/rank{rank:02d}_EXPOSURE.json'
            value = read(path)
            assert value['calls'] == 3 and value['epoch'] == 1
            assert len(value['indices']) == 2 and all(value['valid'])
            assert set(value['indices']) <= set(ids)
            seen.extend(value['indices']); sources.append(ref(path))
        assert len(seen) == len(set(seen)) == 32
        lives = [p for p in folder.glob('epoch*/LIVE.json')]
        assert lives
        path = max(lives, key=lambda p: read(p)['epoch'])
        live = read(path)
        assert live['calls'] == 3 and live['step'] > 0
        assert math.isfinite(live['loss']) and live['loss'] >= 0
        assert math.isfinite(live['gradient']) and live['gradient'] > 0
        gradient_seen = True
    else:
        init_path = folder / 'INITIALIZATION.json'
        init = read(init_path)
        assert not init['TEST_read'] and init['no_historical_learned_init']
        assert init['feedback'] == ref(cfg['feedback'])
        assert init['updated'] == ['attention', 'heads'] and init['global_batch'] == 64
        assert init['score_weights'] == dict(NC=10, DAC=13, DDC=6, TTC=14, EP=15, comfort=2)
        sources.append(ref(init_path))
        path = folder / 'LIVE.json'; live = read(path)
        assert live['completed'] > 0 and live['total'] == 5364
        assert math.isfinite(live['loss']) and live['loss'] >= 0
        gradient_seen = False  # Kernel checks finite gradients but does not log their norms.
    sources.append(ref(path))
    full = folder / 'B21_COST_AND_COURSE_ACCEPTANCE.json'
    save(output, dict(status='PASS_B21_FORMAL_TRAINING_EARLY_CONTENT', time=stamp(),
        group=group, stage=stage, task=item[stage], node=started['owner']['node'],
        seconds_after_start=elapsed, actual_live=live, direct_gradient_norm_recorded=gradient_seen,
        full_course_already_finished=full.exists(), source_identities_and_TRAIN_only_checked=True,
        sources=sources, not_a_full_course_or_final_model_acceptance=True,
        CPU_only_no_DLC_task_or_GPU_allocated=True))
    print('B21_EARLY_TRAINING_CONTENT_PASS', group, stage, elapsed, live['loss'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', choices=['G1_FULL_REFERENCE', 'G2_INITIAL_ONLY'], required=True)
    parser.add_argument('--stage', choices=['A', 'F'], required=True)
    args = parser.parse_args()
    main(args.group, args.stage)
