"""Inspect real outputs during full TRAIN generation, before final aggregation."""
from native_common_v1 import *
import argparse, itertools


def main(exp):
    import numpy as np
    pointer = ROOT / f'selection/{exp}/CURRENT_REVIEW.json'
    path = Path(read(pointer)['path']) if pointer.exists() else ROOT / f'selection/{exp}/CURVE_REVIEW_V1.json'
    review = read(path)
    assert review['status'] == 'FROZEN_NATIVE_UPDATED_CHECKPOINT_BY_FULL_TUNE'
    segment = review['selected_segment']
    base = ROOT / f'evaluation/{exp}/segment{segment:02d}/TRAIN/generation'
    target = base / 'EARLY_CONTENT_ACCEPTANCE_V1.json'
    if target.exists():
        print('EARLY_FULL_TRAIN_ALREADY_CHECKED', exp, flush=True)
        return
    scope = 'formal' if exp in ['S221_S10', 'S222_H25'] else read(ROOT / 'resources/ACTIVE_TRAINING_SCOPES_V1.json')[exp]
    source = ROOT / f'runs/{exp}/{scope}/segment{segment:02d}/COMPLETE.json'
    meta = read(NV / 'resources/DATA.json')
    membership = set(meta['indices']['TRAIN'])
    checked = []
    for folder in itertools.islice((base / 'cases').iterdir(), 4):
        receipt = folder / 'COMPLETE.json'
        if not receipt.exists():
            continue
        d = read(receipt)
        assert d['model_source'] == ref(source) and d['noises'] == list(range(5))
        assert d['ordinary_native5steps']
        assert meta['rows'][d['index']]['token'] == d['token'] and d['index'] in membership
        assert ref(d['array']['path']) == d['array']
        a = np.load(d['array']['path'])
        assert a.shape == (5, 8, 3) and np.isfinite(a).all()
        checked.append(dict(case=ref(receipt), shape=list(a.shape),
                            max_abs=float(abs(a).max()), actual_noises=5))
    assert len(checked) >= 2
    complete = 0
    for rank in range(64):
        done = base / 'workers' / f'rank{rank:03d}_V4.json'
        live = base / 'workers' / f'rank{rank:03d}_LIVE_V4.json'
        if done.exists():
            complete += read(done)['scenes']
        elif live.exists():
            complete += read(live)['completed']
    save(target, dict(status='PASS_UPDATED_NATIVE_FULL_TRAIN_EARLY_ACTUAL_PLAN_CONTENT',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(), experiment=exp,
        model=ref(source), checked=checked, completed_worker_progress_lower_bound=complete,
        planned_scenes=85813, selection_uses_TUNE_only=True, no_TEST_score_read=True,
        independent_content_checker=ref(__file__)))
    print('EARLY_FULL_TRAIN_CONTENT_PASS', exp, complete, len(checked), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('experiment')
    main(parser.parse_args().experiment)
