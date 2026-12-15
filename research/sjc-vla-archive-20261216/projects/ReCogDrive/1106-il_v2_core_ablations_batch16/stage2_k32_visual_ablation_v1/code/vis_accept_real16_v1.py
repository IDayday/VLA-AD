"""Independent real16 content, exact initialization and bounded update check."""
from vis_common_v1 import *
import argparse


def main(mode):
    import torch
    cfg = read(ROOT / 'configs' / (mode + '.json'))
    root = Path(cfg['workflow_root']) / 'F'
    dsw = root / 'DSW_TWO_UPDATES_V2'
    actual = root / 'REAL16_TWO_UPDATES_V1'
    receipt = read(actual / 'COST_AND_COURSE.json')
    assert receipt['world'] == 16 and receipt['updates'] == 2 and receipt['valid_exposures'] == 128
    assert receipt['engineering_only'] and receipt['all_rank_weights_equal']
    left = read(dsw / 'epoch0/rank00_FINAL.json')
    assert left['weights_sha256'] == read(actual / 'epoch0/rank00_FINAL.json')['weights_sha256']
    first = read(dsw / 'epoch1/rank00_EXPOSURE.json')
    rows = [read(actual / f'epoch1/rank{r:02d}_EXPOSURE.json')['indices'] for r in range(16)]
    assert [rows[r][j] for j in range(4) for r in range(16)] == first['indices']
    def tensors(folder, epoch):
        value = torch.load(folder / f'epoch{epoch}/weights.pt', map_location='cpu', weights_only=False, mmap=True)
        return {prefix + '.' + k: v.float() for prefix in ['attention', 'heads', 'scene_adapter']
                if value[prefix] is not None for k, v in value[prefix].items()}
    initial = tensors(dsw, 0); a = tensors(dsw, 1); b = tensors(actual, 1)
    assert a.keys() == b.keys() == initial.keys()
    dot = norm_a = norm_b = delta2 = 0.; maximum = 0.
    changed = []
    for key in a:
        aa = (a[key]-initial[key]).double(); bb = (b[key]-initial[key]).double()
        dot += float((aa*bb).sum()); norm_a += float(aa.square().sum()); norm_b += float(bb.square().sum())
        delta2 += float((aa-bb).square().sum()); maximum = max(maximum, float((aa-bb).abs().max()))
        changed.append(dict(name=key, elements=a[key].numel(), DSW_changed=bool(aa.abs().max()>0), actual16_changed=bool(bb.abs().max()>0)))
    assert norm_a > 0 and norm_b > 0
    cosine = dot / (norm_a*norm_b)**.5
    relative_L2 = (delta2/norm_a)**.5
    # PPU full-batch and all-reduced microbatches are not bitwise training.
    # Thresholds are recorded before the real16 jobs are submitted.
    assert cosine >= .99 and relative_L2 <= .1 and maximum <= .0002, (cosine, relative_L2, maximum)
    save(ROOT / 'acceptance' / (mode + '_REAL16_V1.json'), dict(status='PASS_VISUAL_F_REAL16_INITIALIZATION_EXPOSURE_AND_UPDATES',
        time=stamp(), mode=mode, course=ref(actual / 'COST_AND_COURSE.json'),
        exact_initial_weights_and_global_first_batch=True, updates=2, exposures=128,
        update_cosine=cosine, update_relative_L2=relative_L2, max_parameter_difference=maximum,
        actual_parameter_changes=changed, not_claiming_bitwise_training_reproducibility=True,
        full_training_and_all_evaluations_still_required=True))
    print('VISUAL_F_INDEPENDENT_REAL16_PASS', mode, cosine, relative_L2, maximum, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--mode', choices=['NO_DINO', 'REUSE_RCD'], required=True)
    main(p.parse_args().mode)
