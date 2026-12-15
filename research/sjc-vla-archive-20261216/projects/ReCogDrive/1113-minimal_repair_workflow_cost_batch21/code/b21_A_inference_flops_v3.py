"""Short inference-only algebra probe; no formal training or timing grid repeated."""
from b21_native_setup_v1 import *


def main():
    native_setup('A_inference_arithmetic_probe')
    import torch
    from b13_v1_core import Data, make_model
    from b21_flop_counter_v4 import CounterMode
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = core_config('B21_A_INFERENCE_FLOPS')
    data = Data(cfg)
    indices = list(map(int, data.ids[:2]))
    batch = {k: v.cuda() for k, v in data.batch(indices).items() if k != 'target'}
    model = make_model(cfg).cuda().eval().requires_grad_(False)
    with torch.inference_mode(), torch._dynamo.config.patch(disable=True), CounterMode() as counter:
        output = model(batch)
    assert output['trajectory'].shape == (2, 33, 8, 3)
    counts = counter.result()
    assert not counts['formula_errors'] and not counts['uncovered_operators']
    training = read(ROOT / 'engineering/A_DSW_FLOPS_V3.json')['phases']['forward']
    assert counts['registered_kernel_FLOPs'] == training['registered_kernel_FLOPs'], (counts['registered_kernel_FLOPs'], training['registered_kernel_FLOPs'])
    save(ROOT / 'engineering/A_INFERENCE_ONLY_FLOPS_V3.json', dict(
        status='COMPLETE_B21_A_INFERENCE_ONLY_SHORT_ARITHMETIC_PROBE', time=stamp(),
        indices=indices, scenes=2, candidates=33, calls_per_candidate=3,
        shapes={k: list(v.shape) for k, v in batch.items()}, counts=counts,
        no_loss_no_backward_no_optimizer=True, no_historical_trained_A_loaded=True,
        input_prefix_is_engineering_reuse_only=True, no_ordinary_result_claim=True,
        process_local_eager_only=True, production_graph_unchanged=True))
    print('B21_A_INFERENCE_ONLY_FLOPS', counts['registered_kernel_FLOPs'], counts['estimated_scalar_FLOPs'], flush=True)


if __name__ == '__main__':
    main()
