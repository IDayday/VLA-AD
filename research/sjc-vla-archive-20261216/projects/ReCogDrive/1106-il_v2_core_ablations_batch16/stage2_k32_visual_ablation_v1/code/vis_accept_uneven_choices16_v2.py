"""Unequal 17 chunks on actual 16 devices; independent fixed-math comparison."""
from vis_common_v1 import *
import argparse


def main(mode):
    import numpy as np
    cfg = read(ROOT / 'configs' / (mode + '.json'))
    root = Path(cfg['workflow_root']) / 'choices/REAL16_CHOICES_PROGRESS_V2/TUNE'
    reference = read(ROOT / 'engineering/progress_dsw_v2' / mode / 'COMPLETE.json')
    assert reference['status'] == 'PASS_DSW_2176_UNEVEN_GATE_REFERENCE'
    rows = []
    for epoch in [0, 1]:
        old = np.load(next(r['result']['path'] for r in reference['rows'] if r['epoch'] == epoch))
        shards = [np.load(read(root / f'epoch{epoch}/rank{r:02d}.json')['result']['path']) for r in range(16)]
        assert [len(s['indices']) for s in shards] == [256] + [128]*15
        ids = np.concatenate([s['indices'] for s in shards]); assert len(ids) == len(np.unique(ids)) == 2176
        lookup = {int(i): j for j, i in enumerate(ids)}
        order = [lookup[int(i)] for i in old['indices']]
        scores = np.concatenate([s['scores'] for s in shards])[order]
        logits = np.concatenate([s['component_logits'] for s in shards])[order]
        score_error = float(abs(scores-old['scores']).max())
        logit_error = float(abs(logits-old['component_logits']).max())
        assert score_error <= 2e-4 and logit_error <= 2e-4
        assert np.array_equal(scores.argmax(1), old['choice'])
        rows.append(dict(epoch=epoch, scenes=2176, actual_devices=16,
            shard_scenes=[256]+[128]*15, score_max_error=score_error,
            logit_max_error=logit_error, all_choices_exact=True))
    launch = read(root / 'launch/COMPLETE.json')
    assert launch['status'] == 'PASS_VISUAL_F_CHOICES_ACTUAL16' and launch['engineering_only']
    counters = [read(root / f'launch/rank{r:02d}_PROGRESS.json')['cumulative_scene_epochs'] for r in range(16)]
    assert counters == [512] + [256]*15 and sum(counters) == 4352
    save(ROOT / 'acceptance' / (mode + '_UNEQUAL_CHOICES_REAL16_V2.json'), dict(
        status='PASS_VISUAL_F_REAL16_UNEQUAL_SHARDS_AND_PARENT_PROGRESS', time=stamp(), mode=mode,
        rows=rows, scene_epoch_progress_sum=sum(counters), launcher_only_public_progress=True,
        scientific_inputs_weights_batches_and_outputs_unchanged=True))
    print('VISUAL_REAL16_UNEQUAL_SHARDS_PROGRESS_PASS', mode, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--mode', choices=['NO_DINO', 'REUSE_RCD'], required=True)
    main(p.parse_args().mode)
