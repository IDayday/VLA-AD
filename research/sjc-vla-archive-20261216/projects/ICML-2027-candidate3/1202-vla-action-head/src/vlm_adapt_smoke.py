"""Verify the sparse native replay, frozen control and live action-loss gradients."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from vlm_prefix import TASK, configure_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--count', type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    configure_runtime(args.out / 'runtime')

    import torch
    from action_head import ActionHead, HeadConfig
    from pack_labels import atomic_json
    from train_head import seeded
    from vlm_adapt import Adaptation, NativeTrace, SCHEMA, norm_from_weights
    from vlm_adapt_data import Panel, batch_to_device
    from vlm_prefix import WEIGHTS

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    started = time.monotonic()
    trace = NativeTrace(device)
    load_seconds = time.monotonic() - started
    panel = Panel('TRAIN-4k')
    ids = np.arange(args.count)
    inputs = [panel.inputs(int(i)) for i in ids]
    observed, records = [], []
    for i, (image, states) in zip(ids, inputs, strict=True):
        started = time.monotonic()
        row, details = trace.encode(image, states)
        seconds = time.monotonic() - started
        observed.append(row)
        records.append(details | {'seconds': seconds, 'token': panel.tokens[int(i)], 'image': str(image)})
    arrays = {key: np.stack([row[key] for row in observed]) for key in SCHEMA}
    cache_bytes = sum(array.nbytes for array in arrays.values()) / len(ids)
    start_write = time.monotonic()
    for key in arrays:
        np.save(args.out / f'{key}.npy', arrays[key], allow_pickle=False)
    write_seconds = time.monotonic() - start_write
    batch = batch_to_device(arrays, device)
    old_prefix, old_aux = panel.baseline_features(ids)
    if not np.array_equal(old_aux, arrays['aux']):
        raise ValueError('Recomputed raw state differs from baseline corpus')
    native_norm = trace.decoder.norm
    norm, eps = norm_from_weights(WEIGHTS, device)
    if not torch.equal(norm, native_norm.weight) or eps != native_norm.variance_epsilon:
        raise ValueError('RMSNorm parameters differ from the actual VLM')
    labels, metrics = (torch.from_numpy(x).to(device) for x in panel.supervision(ids))
    result = {'rows': records, 'weight_load_s': load_seconds,
              'bytes_per_row': cache_bytes, 'cache_write_s': write_seconds,
              'parameters': {}, 'branches': {}, 'shape': {k: list(v.shape) for k, v in arrays.items()}}
    result['baseline_reproduction_max_abs'] = float(np.abs(old_prefix.astype('f4') - arrays['base'].astype('f2')).max())
    result['baseline_reproduction_exact'] = int(np.equal(old_prefix, arrays['base'].astype('f2')).sum())
    model = None
    for mode in ('frozen', 'post', 'vlm'):
        seeded(1202)
        model = ActionHead(HeadConfig(), TASK / 'cache/cells256.npz', TASK / 'cache/tracking-native-v22', device)
        adapt = Adaptation(norm, eps, mode).to(device)
        parameters = [*model.parameters(), *adapt.parameters()]
        optimizer = torch.optim.AdamW(parameters, lr=1e-3)
        frozen = adapt(batch, enabled=False)
        if not torch.equal(adapt(batch), frozen):
            raise ValueError('Zero-initialized adaptation is not equal to the frozen branch')
        result['parameters'][mode] = sum(p.numel() for p in adapt.parameters())
        measurements = []
        for step in range(4):
            seeded(1202+step)
            torch.cuda.synchronize()
            clock = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss, _ = model.losses(adapt(batch), batch['aux'], labels, metrics)
            loss.backward()
            gradients = {name: float(parameter.grad.norm().item()) for name, parameter in adapt.named_parameters()}
            optimizer.step()
            torch.cuda.synchronize()
            measurements.append({'loss': loss.item(), 'grad_norms': gradients, 'seconds': time.monotonic()-clock})
        after = adapt(batch).detach()
        if not torch.equal(adapt(batch, enabled=False), frozen):
            raise ValueError('Disabling trained adaptation does not restore native pooled input')
        result['branches'][mode] = {'steps': measurements, 'off_max_abs': 0.,
                                    'on_max_abs': (after.float() - frozen.float()).abs().max().item()}
        if adapt.adapter is not None:
            if not all(value > 0. for value in measurements[-1]['grad_norms'].values()):
                raise ValueError('A low-rank parameter received no decision gradient')
            if result['branches'][mode]['on_max_abs'] <= 0.:
                raise ValueError('Optimization failed to alter the branch feature')
        if mode == 'vlm':
            with torch.no_grad():
                online = np.stack([trace.encode(image, states, adapter=adapt.adapter)[0]['base']
                                    for image, states in inputs])
            online = torch.from_numpy(online.astype(np.float16)).to(device)
            result['online_replay_max_abs'] = (online.float() - after.float()).abs().max().item()
            result['online_replay_mean_abs'] = (online.float() - after.float()).abs().mean().item()
            online_np = online.cpu().numpy()
            replay_np = after.cpu().numpy()
            low = np.nextafter(online_np, np.float16(-np.inf))
            high = np.nextafter(online_np, np.float16(np.inf))
            result['online_replay_different_elements'] = int(np.count_nonzero(online_np != replay_np))
            result['online_replay_elements'] = int(online_np.size)
            result['online_replay_outside_one_fp16_ulp'] = int(np.count_nonzero((replay_np < low) | (replay_np > high)))
            # FP32 reductions and the adapter GEMM can accumulate in another
            # order online. Verify closeness and unchanged realized decisions.
            result['online_replay_relative_l2'] = (online.float() - after.float()).norm().item() / online.float().norm().item()
            model.eval()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                online_actions, _ = model.decide(online, batch['aux'])
                replay_actions, _ = model.decide(after, batch['aux'])
            result['online_replay_different_actions'] = int(torch.count_nonzero(online_actions != replay_actions))
            if (result['online_replay_max_abs'] > 5e-3 or result['online_replay_mean_abs'] > 1e-7 or
                    result['online_replay_different_actions']):
                raise ValueError(f'Cached and directly injected native features differ: {result}')
    if result['parameters']['post'] != result['parameters']['vlm']:
        raise ValueError('Added parameter budgets differ')
    if any(p.grad is not None for p in trace.encoder.model.parameters()):
        raise ValueError('The frozen checkpoint received gradients')
    result['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
    result['action_head_parameters'] = sum(p.numel() for p in model.parameters())
    result['status'] = 'PASS'
    atomic_json(args.out / 'PASS.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
