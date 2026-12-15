"""CPU-only parameter census using the actual frozen factories, without forwards."""
from pathlib import Path
import argparse, json, os, sys, time

ROOT = Path(__file__).resolve().parents[1]
B16 = ROOT.parent
sys.path.insert(0, str(B16 / 'frozen/train_v1'))
from b13_common import environment, read, atomic, ref, stamp


def main(part):
    start = time.monotonic()
    cfg_path = ROOT / 'configs/S255_LEARNED_D48_RANDOM_C2026111601.json'
    cfg = read(cfg_path)
    environment('S255_parameter_count_' + part, 'legacy' if part == 'A' else 'drivor')
    import torch
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized(), 'Parameter census must remain CPU-only'
    if part == 'A':
        from b13_il_core import make_model
        model = make_model(cfg)
        counted = model.bridge
        sources = [B16 / 'frozen/train_v1/b13_il_core.py', B16 / 'frozen/train_v1/b13_v1_train.py']
    else:
        from b8s2_model_v1 import native_parts
        counted, _ = native_parts()
        counted.requires_grad_(False)
        counted['attention'].requires_grad_(True)
        counted['heads'].requires_grad_(True)
        sources = [B16 / 'code/score_ddp.py']
    result = dict(
        status='PASS_S255_ACTUAL_FACTORY_PARAMETER_CENSUS', time=stamp(), part=part,
        total_parameters=sum(p.numel() for p in counted.parameters()),
        trainable_parameters=sum(p.numel() for p in counted.parameters() if p.requires_grad),
        frozen_parameters=sum(p.numel() for p in counted.parameters() if not p.requires_grad),
        configuration=ref(cfg_path), sources=[ref(p) for p in sources],
        all_banks_share_architecture=True, no_GPU_forward_or_training=True,
        excludes_frozen_VLM_DINO_and_final_G=True, wall_seconds=time.monotonic()-start)
    assert not torch.cuda.is_initialized()
    atomic(ROOT / ('analysis/PARAMETERS_' + part + '_V1.json'), result, True)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--part', choices=['A','F'], required=True)
    main(parser.parse_args().part)
