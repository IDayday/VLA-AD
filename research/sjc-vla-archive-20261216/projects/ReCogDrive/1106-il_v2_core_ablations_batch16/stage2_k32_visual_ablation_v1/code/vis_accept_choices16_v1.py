"""All sixteen devices evaluate the same fixed F fixtures as the DSW reference."""
from vis_common_v1 import *
import argparse


def main(mode):
    import numpy as np
    cfg = read(ROOT / 'configs' / (mode + '.json'))
    base = Path(cfg['workflow_root']) / 'choices'
    rows = []
    for epoch in [0, 1]:
        dsw = read(base / f'DSW_CHOICES_V1/TUNE/epoch{epoch}/rank00.json')
        reference = np.load(dsw['result']['path'])
        actual = [np.load(read(base / f'REAL16_CHOICES_V1/TUNE/epoch{epoch}/rank{r:02d}.json')['result']['path']) for r in range(16)]
        assert all(len(a['indices']) == 128 for a in actual)
        ids = np.concatenate([a['indices'] for a in actual])
        assert len(ids) == len(np.unique(ids)) == 2048
        pos = {int(v): i for i, v in enumerate(ids)}
        order = [pos[int(v)] for v in reference['indices']]
        scores = np.concatenate([a['scores'] for a in actual])[order]
        logits = np.concatenate([a['component_logits'] for a in actual])[order]
        score_error = float(abs(scores-reference['scores']).max())
        logit_error = float(abs(logits-reference['component_logits']).max())
        assert score_error <= 2e-4 and logit_error <= 2e-4
        assert np.array_equal(scores.argmax(1), reference['choice'])
        rows.append(dict(epoch=epoch, scenes=2048, batch=128, devices=16,
            score_max_error=score_error, logit_max_error=logit_error, all_choices_exact=True))
    save(ROOT / 'acceptance' / (mode + '_CHOICES_REAL16_V1.json'), dict(
        status='PASS_VISUAL_F_REAL16_JOINT_CHOICES', time=stamp(), mode=mode, rows=rows,
        same_256_global_position_batches_as_core=True, labels_not_forward_inputs=True,
        full_formal_population_results_still_required=True))
    print('VISUAL_REAL16_JOINT_CHOICE_PARITY_PASS', mode, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--mode', choices=['NO_DINO', 'REUSE_RCD'], required=True)
    main(p.parse_args().mode)
