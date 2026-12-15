"""Replay raw current images against the cached pre-language spatial vision."""
from vis_common_v1 import *
import fcntl
import pickle
import resource
import time


def main():
    lockpath = B16 / 'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock'
    lockpath.parent.mkdir(parents=True, exist_ok=True)
    lock = lockpath.open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX)
    setup('raw_visual_identity')
    import b13_common
    b13_common.environment('visual/raw_identity', 'legacy')
    sys.path.insert(0, str(ROOT / 'code'))
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModel
    from vis_model_v1 import pool_raw
    torch.set_num_threads(1); torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    sources = read(ROOT / 'manifests/SOURCES_V1.json')
    old = read(sources['raw_export']['path'])
    checkpoint = Path(sources['original_VLM']) / 'model.safetensors'
    assert ref(checkpoint) == old['checkpoint']
    original = AutoModel.from_pretrained

    def eager(*args, **kwargs):
        kwargs['use_flash_attn'] = False
        return original(*args, **kwargs)

    AutoModel.from_pretrained = eager
    from model.recogdrive_backbone import RecogDriveBackbone
    from model.utils.internvl_preprocess import load_image
    backbone = RecogDriveBackbone('internvl', sources['original_VLM'], 'cuda').eval().requires_grad_(False)
    vision = backbone.model.vision_model
    versions = [(p, p._version) for p in backbone.parameters()]
    metadata = read(NV / 'resources/DATA.json')
    rows = []
    start = time.perf_counter(); cpu = time.process_time()
    for index in metadata['indices']['TRAIN'][:2]:
        row = metadata['rows'][index]
        with Path(row['raw_path']).open('rb') as f:
            frames = pickle.load(f)
        frame = frames[int(row['frame_index'])]
        assert frame['token'] == row['token']
        image_path = Path(row['sensor_root']) / frame['cams']['CAM_F0']['data_path']
        image = Image.open(image_path).convert('RGB')
        pixels = load_image(np.asarray(image), max_num=12).cuda().to(torch.bfloat16)
        assert pixels.shape == (9, 3, 448, 448)
        with torch.no_grad():
            output = vision(pixels, output_hidden_states=False, return_dict=True).last_hidden_state[:, 1:].contiguous()
            live_pooled = pool_raw(output).cpu().view(torch.uint16).numpy()
            observed = output.cpu().view(torch.uint16).numpy()
        cached = read(RAW / 'cases' / row['token'] / 'COMPLETE.json')
        with np.load(cached['raw']['path']) as z:
            raw = z['raw']
        assert np.array_equal(observed, raw), ('Current frozen visual differs from old raw cache', index)
        offline_pooled = pool_raw(torch.from_numpy(raw.copy())).view(torch.uint16).numpy()
        assert np.array_equal(live_pooled, offline_pooled), ('CPU and GPU spatial pooling differ', index)
        rows.append(dict(index=index, token=row['token'], image=ref(image_path), raw_receipt=ref(RAW / 'cases' / row['token'] / 'COMPLETE.json'),
            raw_shape=list(raw.shape), frozen_visual_bits_exact=True, pooled_CPU_GPU_bits_exact=True,
            pooling='row-major explicit 16-term float32 sum, multiply 1/16, BF16 rounding',
            no_language_or_action_forward=True))
    assert all(p._version == version and p.grad is None for p, version in versions)
    save(ROOT / 'engineering/RAW_VISION_IDENTITY_DSW_V1.json', dict(status='PASS_CURRENT_IL_RAW_VISUAL_AND_PACKED_CPU_GPU_IDENTITY',
        time=stamp(), rows=rows, checkpoint=ref(checkpoint), export=sources['raw_export'],
        no_model_parameter_changed=True, CPU_seconds=time.process_time()-cpu,
        wall_seconds=time.perf_counter()-start, peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peak_GPU_bytes=torch.cuda.max_memory_allocated(), original_backbone_constructor_cost_not_in_this_loop_wall=True,
        not_a_deployment_latency_or_full_population_score=True))
    print('VISUAL_CURRENT_IL_RAW_AND_CPU_GPU_POOL_IDENTITY_PASS', flush=True)


if __name__ == '__main__':
    main()
