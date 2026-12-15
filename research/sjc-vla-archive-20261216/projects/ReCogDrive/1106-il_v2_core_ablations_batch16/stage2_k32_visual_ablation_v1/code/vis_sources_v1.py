"""Freeze the original K32 A, true feedback and raw spatial-vision contracts."""
from vis_common_v1 import *


def main():
    import numpy as np
    baseline_path = B16 / 'resources/NEW_BASELINE.json'
    base = read(baseline_path)
    assert base['K'] == 32 and base['dose'] == 1 and base['seed'] == 20261027
    assert base['pairs_count'] == 2386 and not base['no_CEM'] is False
    cfg = read(base['config']['path'])
    initialization = Path(base['scorer']['path']).parent.parent / 'INITIALIZATION.json'
    init = read(initialization)
    pred = init['behavior_prediction']
    assert pred == ref(pred['path'])
    assert init['IL_feedback'] == base['feedback'] == ref(base['feedback']['path'])
    assert init['no_historical_learned_init'] and init['views'] == 'current front only'
    assert init['updated'] == ['attention', 'heads']
    assert base['auxiliary'] == ref(base['auxiliary']['path'])
    raw_proof = read(RAW / 'COMPLETE.json')
    assert raw_proof['scenes'] == 115434 and raw_proof['all_bridge_bit_exact']
    assert raw_proof['raw_before_pixel_shuffle_and_language_projection']
    meta = read(NV / 'resources/DATA.json')
    old = read(B8 / 'manifests/DATA.json')
    assert old['scenes'] == len(meta['rows']) == 115434
    tokens = [r['token'] for r in meta['rows']]
    assert tokens == old['tokens']
    # Only inspect a representative contract here. Complete original cache
    # acceptance is reused; every numerical raw file is checked on packing.
    samples = []
    for i in meta['indices']['TRAIN'][:4]:
        p = RAW / 'cases' / tokens[i] / 'COMPLETE.json'
        item = read(p)
        assert item['index'] == i and item['token'] == tokens[i]
        assert item['shape'] == [9, 1024, 1024] and item['bridge_bit_exact']
        assert item['dtype'] == 'BF16_uint16'
        samples.append(ref(p))
    sources = dict(status='PASS_DECLARED_K32_F_ONLY_VISUAL_SOURCE_MANIFEST', time=stamp(),
        baseline=ref(baseline_path), baseline_F_initialization=ref(initialization),
        original_A_E4=base['auxiliary'], behavior_prediction=pred, feedback=base['feedback'],
        native_F=init['native_DrivoR'], native_position_ego_hashes=init['frozen_hashes'],
        metadata=ref(NV / 'resources/DATA.json'), raw_visual=ref(RAW / 'COMPLETE.json'),
        raw_export=ref(B8 / 'cache/frozen_visual_v1/COMPLETE.json'), raw_samples=samples,
        original_VLM=read(NV / 'il_baseline/resources/MODEL.json')['VLM'],
        raw_layer='Final frozen InternViT patch output, before pixel shuffle and visual-language MLP; CLS excluded',
        original_shape=[9, 1024, 1024], spatial_grid_per_tile=[32, 32],
        packed_rule='Fixed nonlearned 4x4 cell mean: 32x32 -> 8x8 per tile, float32 reduction then BF16',
        packed_shape=[576, 1024], cache_dtype='uint16 bit representation of BF16',
        adapter='LN1024, Linear1024->256; learned tile/grid positions; 16 shared query tokens; one 8-head cross-attention and 256->512->256 FFN',
        raw_current_IL_function_replay_still_required=True,
        no_bridge_or_language_representation_substitution=True,
        ordinary_current_front_only=True, no_new_training_labels=True)
    save(ROOT / 'manifests/SOURCES_V1.json', sources)
    for mode in ['NO_DINO', 'REUSE_RCD']:
        config = dict(mode=mode, K=32, dose=1., seed=20261027, epochs=4, global_batch=64,
            updates_per_epoch=1341, total_updates=5364, TRAIN_scenes=85813,
            initialization='Native Nav1 attention and six heads; original trajectory-position and ego frozen',
            attention_lr=1e-5, heads_lr=3e-5, adapter_lr=1e-5, weight_decay=.0001,
            gradient_clip=1., scheduler='four-epoch cosine with 0.1 floor, continuous',
            sampling='natural real TRAIN, same seed+epoch permutation and valid tail mask as formal core',
            component_weights=dict(NC=10, DAC=13, DDC=6, TTC=14, EP=15, comfort=2),
            scene_tokens=16, scene_width=256,
            original_A_E4=base['auxiliary'], source_manifest=ref(ROOT / 'manifests/SOURCES_V1.json'),
            name='B16_VIS_' + mode + '_S20261027', GPU_priority=40, CPU_priority=39,
            workflow_root=str(ROOT / mode / 'workflow_v1'), no_A_or_expert_training=True,
            no_CEM=True, no_synthetic=True)
        save(ROOT / 'configs' / (mode + '.json'), config)
    print('VISUAL_SOURCES_AND_TWO_CONFIGS_PREPARED', flush=True)


if __name__ == '__main__':
    main()
