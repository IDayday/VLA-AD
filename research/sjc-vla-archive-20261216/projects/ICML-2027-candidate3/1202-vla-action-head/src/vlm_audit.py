"""Verify the frozen ReCogDrive prefix against existing native representations."""

from __future__ import annotations

import argparse
import ast
import gzip
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np

from vlm_extract import policy_inputs, read_json, training_label
from vlm_prefix import (
    TASK, UPSTREAM, WEIGHTS, WEIGHT_SHA256, ReCogDrivePrefix, configure_runtime,
    load_file_module, load_pixels, observations,
)

PROJECT = Path('/mnt/workspace/ReCogDrive')
B21 = PROJECT / '1113-minimal_repair_workflow_cost_batch21'
RAW_ANCHORS = B21 / 'engineering/raw_prefix_DSW_v2'
TEST_BASE = PROJECT / '1010-il_baseline/features/navtest'
TRAIN_BASE = PROJECT / '1008-il_synthetic/experiment/cache_uniform'
HARD_BASE = PROJECT / '1102-navsim_v2_epdms_evaluation/main_no_cem/navhard/interfaces'
IL_CHECKPOINT = WEIGHTS.parent / 'ReCogDrive-2B-IL/ReCogDrive_Diffusion_Planner_2B_IL.ckpt'
RL_CHECKPOINT = WEIGHTS.parent / 'ReCogDrive-2B-RL/ReCogDrive_Diffusion_Planner_2B_RL.ckpt'


def compare(value, reference):
    a = np.asarray(value, np.float64)
    b = np.asarray(reference, np.float64)
    difference = a-b
    return {'max_abs': float(np.abs(difference).max()), 'mean_abs': float(np.abs(difference).mean()),
            'rmse': float(np.sqrt(np.mean(difference**2))),
            'cosine': float((a.ravel() @ b.ravel()) / (np.linalg.norm(a.ravel()) * np.linalg.norm(b.ravel())))}


def native_wrapper(model):
    """Invoke the frozen original forward, using the same loaded parameters."""
    import torch

    sys.path.insert(0, str(UPSTREAM.parent))
    from model.recogdrive_backbone import RecogDriveBackbone

    original = RecogDriveBackbone.__new__(RecogDriveBackbone)
    torch.nn.Module.__init__(original)
    original.model = model.model
    original.tokenizer = model.tokenizer
    original.num_image_token = 256
    return original


def original_prompt(history, command):
    source = UPSTREAM/'recogdrive_features.py'
    structure = ast.parse(source.read_text(), filename=str(source))
    fmt = next(node for node in structure.body if isinstance(node, ast.FunctionDef) and node.name == 'format_number')
    cls = next(node for node in structure.body if isinstance(node, ast.ClassDef) and node.name == 'ReCogDriveFeatureBuilder')
    compute = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'compute_features')
    prompt_block = next(node.orelse for node in compute.body if isinstance(node, ast.If) and node.orelse)
    required = {'navigation_commands', 'command_str', 'history_str', 'prompt', 'output_requirements', 'questions'}
    assignments = [node for node in prompt_block if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id in required for target in node.targets)]
    scope = {'history_trajectory': history, 'high_command_one_hot': command}
    exec(compile(ast.Module(body=[fmt, *assignments], type_ignores=[]), str(source), 'exec'), scope)
    return scope['questions']


def audit(manifests, destination):
    import torch
    import transformers
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    vision = load_file_module('vlm_audit_original_preprocess', UPSTREAM / 'utils/internvl_preprocess.py')
    start = time.perf_counter()
    model = ReCogDrivePrefix()
    official = native_wrapper(model)
    load_seconds = time.perf_counter()-start
    il = torch.load(IL_CHECKPOINT, map_location='cpu', weights_only=False)['state_dict']
    weight = il['agent.action_head.feature_encoder.weight'].cuda()
    bias = il['agent.action_head.feature_encoder.bias'].cuda()
    rl = torch.load(RL_CHECKPOINT, map_location='cpu', weights_only=False)['state_dict']
    rl_weight = rl['agent.action_head.feature_encoder.weight'].cuda()
    rl_bias = rl['agent.action_head.feature_encoder.bias'].cuda()
    test_receipt = read_json(B21/'shared_prefix/final_TEST_prefix_v1/COMPLETE.json')
    test_mapping = np.load(test_receipt['mapping'], mmap_mode='r')
    results = []
    for split in ('TRAIN', 'TUNE', 'TEST', 'NAVHARD'):
        manifest = read_json(manifests / f'{split}.json')
        count = 3 if split == 'TEST' else 2 if split != 'TUNE' else 1
        cases = manifest['rows'][:count]
        for case in cases:
            token = case['token']
            image, states = policy_inputs(case)
            original_pixels = vision.load_image(str(image), max_num=12)
            new_pixels, _ = load_pixels(image)
            if not torch.equal(original_pixels, new_pixels):
                raise ValueError(f'Changed pixels with the published preprocess for {token}')
            started = time.perf_counter()
            output = model.encode(image, states, return_hidden=True)
            latency = time.perf_counter()-started
            history, command, _ = observations(states)
            capture = {}

            def remember_inputs(module, args, kwargs):
                capture.update({key: kwargs[key][0].cpu().numpy() for key in ('input_ids', 'attention_mask')})

            hook = official.model.register_forward_pre_hook(remember_inputs, with_kwargs=True)
            try:
                with torch.inference_mode():
                    reference = official(original_pixels.cuda(), original_prompt(history, command), [len(original_pixels)])
                    native_hidden = reference.hidden_states[-1][0].float().cpu().numpy()
            finally:
                hook.remove()
            np.testing.assert_array_equal(output['input_ids'], capture['input_ids'])
            np.testing.assert_array_equal(output['mask'], capture['attention_mask'])
            np.testing.assert_array_equal(output['hidden'], native_hidden)
            ref_projection = torch.nn.functional.linear(torch.from_numpy(output['hidden']).cuda(), weight, bias).cpu().numpy()
            row = {'token': token, 'split': split, 'forward_s': latency, 'input_image': str(image),
                   'pixel_preprocess_exact': True, 'tokens': int(output['mask'].sum()), 'layout': output['layout'],
                   'same_runtime_official_hidden_exact': True, 'same_runtime_official_prompt_exact': True,
                   'prefix_shape': list(output['prefix'].shape), 'finite': bool(np.isfinite(output['prefix']).all()),
                   'spatial_row_std': float(output['prefix'][:64].astype(np.float32).std(axis=0).mean())}
            if split in ('TRAIN', 'TUNE'):
                label_file = TRAIN_BASE / case['log_name'] / token / 'trajectory_target.gz'
                with gzip.open(label_file, 'rb') as f:
                    target = pickle.load(f)['trajectory'].numpy()
                row['label_max_abs'] = float(np.abs(training_label(case)-target).max())
                if row['label_max_abs'] > 2e-5:
                    raise ValueError(f'GT geometry differs for {token}')
                out = RAW_ANCHORS/token
                mask = np.load(out/'mask.npy')
                np.testing.assert_array_equal(output['mask'], mask)
                np.testing.assert_allclose(output['aux'], np.load(out/'aux.npy'), atol=2e-6, rtol=0.)
                row['native_il_input_maxdiff'] = compare(ref_projection[mask], np.load(out/'z.npy')[mask])
            elif split == 'TEST':
                folder = TEST_BASE / case['log_name'] / token
                with gzip.open(folder/'internvl_feature.gz', 'rb') as f:
                    hidden = pickle.load(f)['last_hidden_state'].numpy()
                mask = output['mask']
                row['published_vlm_hidden'] = compare(output['hidden'][mask], hidden[mask])
                shard, offset = test_mapping[case['global_index']]
                out = Path(test_receipt['shards'][shard])
                np.testing.assert_array_equal(mask, np.load(out/'mask.npy', mmap_mode='r')[offset])
                row['native_il_input_maxdiff'] = compare(ref_projection[mask], np.load(out/'z.npy', mmap_mode='r')[offset][mask])
            else:
                row['synthetic'] = case['synthetic']
                with np.load(HARD_BASE/f'{token}.npz') as hard:
                    mask = output['mask']
                    np.testing.assert_array_equal(mask, hard['mask'][0])
                    np.testing.assert_allclose(output['aux'], hard['aux'][0], atol=2e-6, rtol=0.)
                    projection = torch.nn.functional.linear(torch.from_numpy(output['hidden']).cuda(),
                                                            rl_weight, rl_bias).cpu().numpy()
                    row['native_rl_input_maxdiff'] = compare(projection[mask], hard['z'][0][mask])
                    row['existing_navhard_mask_aux_exact'] = bool(np.array_equal(output['aux'], hard['aux'][0]))
            if not row['finite'] or row['spatial_row_std'] <= 0:
                raise ValueError(f'Invalid pooled feature for {token}')
            results.append(row)
            print(json.dumps(row), flush=True)
    result = {'status': 'PASS', 'weights': str(WEIGHTS), 'weight_sha256': WEIGHT_SHA256,
              'runtime': {'torch': torch.__version__, 'transformers': transformers.__version__,
                          'cuda': torch.version.cuda, 'device': torch.cuda.get_device_name(),
                          'peak_allocated_bytes': torch.cuda.max_memory_allocated()},
              'load_seconds': load_seconds, 'results': results}
    destination.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifests', type=Path, default=TASK/'cache/vlm-manifests')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    configure_runtime(TASK/'cache/vlm-smoke/audit-runtime')
    audit(args.manifests, args.output)
