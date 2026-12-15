"""Two short F-only logical FLOPs probes; no production weights or timing changed."""
from vis_common_v1 import *
import fcntl
import time


def main():
    lock = (B16 / 'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX)
    setup('F_short_flops')
    import numpy as np
    import torch
    from b8s2_model_v1 import native_parts
    from b21_flop_counter_v4 import CounterMode
    from vis_model_v1 import Joint
    from vis_data_v2 import FixedData, Features
    torch.set_num_threads(1); torch.cuda.set_device(0); torch.manual_seed(20261027)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.device_count() == 1
    counters = read(ROOT / 'engineering/FLOPS_COUNTER_SOURCE_V1.json')
    for row in counters['rows']:
        assert sha(row['copy']) == row['sha256']
    parts, _ = native_parts(); parts.cuda().eval().requires_grad_(False)
    cfg = read(ROOT / 'configs/NO_DINO.json')
    data = FixedData(parts, cfg, engineering=False)
    ids = np.asarray(data.meta['indices']['TRAIN'][:4], np.int64)
    ii = torch.as_tensor(ids, device='cuda'); valid = np.ones(4, bool)
    # Actual F setup encodes all 115434 frozen behavior summaries on every rank.
    sources = read(cfg['source_manifest']['path'])
    with np.load(read(sources['behavior_prediction']['path'])['result']['path']) as z:
        plans = z['trajectories'][ids]
    raw_plans = torch.as_tensor(plans, device='cuda')
    with torch.no_grad(), torch._dynamo.config.patch(disable=True):
        with CounterMode() as position:
            value = parts['position'](raw_plans.flatten(2))
    assert value.shape == (4, 33, 256)
    results = []
    begin = time.perf_counter()
    for mode in ['NO_DINO', 'REUSE_RCD']:
        cfg = read(ROOT / 'configs' / (mode + '.json'))
        fixture = Path(cfg['workflow_root']) / 'F/DSW_TWO_UPDATES_V2/epoch0/weights.pt'
        saved = torch.load(fixture, map_location='cpu', weights_only=False, mmap=True)
        parts['attention'].load_state_dict(saved['attention']); parts['heads'].load_state_dict(saved['heads'])
        model = Joint(parts, mode).cuda()
        if model.adapter is not None:
            model.adapter.load_state_dict(saved['scene_adapter'])
            data.features = Features(raw_fallback=False)
            scene = data.source_scene(ids).cuda(non_blocking=True)
        else:
            data.features = None; scene = None
        optimizer = torch.optim.AdamW(model.optimizer_groups(cfg), weight_decay=cfg['weight_decay'])
        parameters = [p for p in model.parameters() if p.requires_grad]

        def forward():
            logits, scores = model(data.queries[ii], data.ego[ii], scene)
            summed, _, _ = data.loss(logits, scores, ids, valid)
            return summed * 16 / 64

        # Initialize Adam state outside instrumentation. This is an engineering
        # copy from the native fixture, never a formal or selected model.
        warm = forward(); warm.backward()
        torch.nn.utils.clip_grad_norm_(parameters, cfg['gradient_clip'], error_if_nonfinite=True)
        optimizer.step(); optimizer.zero_grad(set_to_none=True)
        with torch._dynamo.config.patch(disable=True):
            with CounterMode() as fwd:
                loss = forward()
            with CounterMode() as bwd:
                loss.backward()
            with CounterMode() as opt:
                torch.nn.utils.clip_grad_norm_(parameters, cfg['gradient_clip'], error_if_nonfinite=True)
                optimizer.step()
        assert torch.isfinite(loss)
        phases = {name: counter.result() for name, counter in [('forward', fwd), ('backward', bwd), ('optimizer', opt)]}
        assert phases['forward']['registered_kernel_FLOPs'] > 0 and phases['backward']['registered_kernel_FLOPs'] > 0
        results.append(dict(mode=mode, phases=phases, native_initial_fixture=ref(fixture),
            local_scenes=4, candidates=33, nominal_trainable_parameters=sum(p.numel() for p in parameters),
            original_G_A_and_visual_backbone_not_loaded_or_run=True, only_engineering_copy_updates=2))
        print('VISUAL_F_SHORT_FLOPS_COLLECTED', mode,
            {k: dict(matrix=v['registered_kernel_FLOPs'], scalar=v['estimated_scalar_FLOPs'], unknown=v['uncovered_operators']) for k, v in phases.items()}, flush=True)
        optimizer.zero_grad(set_to_none=True)
    save(ROOT / 'engineering/F_SHORT_FLOPS_V1.json', dict(status='COLLECTED_VISUAL_F_LOGICAL_FLOPS_REQUIRES_COVERAGE_REVIEW',
        time=stamp(), rows=results, frozen_position_forward=position.result(),
        formal_world=16, formal_updates=5364, global_executed_scenes_per_step=64,
        formal_position_setup_scenes_per_rank=115434, MAC_FLOPs=2,
        hardware_instruction_or_cycle_measurement=False, no_production_weight_or_output_or_timing_changed=True,
        only_DSW_short_instrumentation=True, formal_allocation_cost_separate=True,
        excluded_scope=['NCCL communication', 'I/O and CPU preprocessing', 'random sampling', 'full-TRAIN scalar gap-scale precomputation outside model'],
        scalar_approximations_and_unknown_operators_kept=True, counter_sources=ref(ROOT / 'engineering/FLOPS_COUNTER_SOURCE_V1.json'),
        probe_wall_seconds=time.perf_counter()-begin))


if __name__ == '__main__':
    main()
