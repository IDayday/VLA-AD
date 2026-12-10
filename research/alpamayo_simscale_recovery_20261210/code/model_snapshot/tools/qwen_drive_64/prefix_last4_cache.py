"""Lossless observed-context cut before language layer28; profiling prototype."""
import torch

from tools.qwen_drive_64.prefix import scene_from_record, pool_prefix
from tools.qwen_drive_64.trainable_prefix import differentiable_pool_prefix


SCHEMA = 'qwendrive35_frozen_language0to27_input_last4_v1'
LAST1_SCHEMA = 'qwendrive35_frozen_language0to30_input_last1_v1'
LANGUAGE_INPUT_SCHEMA = 'qwendrive35_frozen_visual_language_input_v1'


class _ObservedCutCaptured(Exception):
    pass


def tensor_tree(value, device, memo=None):
    memo = {} if memo is None else memo
    if isinstance(value, torch.Tensor):
        if id(value) not in memo:
            memo[id(value)] = value.detach().to(device)
        return memo[id(value)]
    if isinstance(value, dict):
        return {key: tensor_tree(item, device, memo) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(tensor_tree(item, device, memo) for item in value)
    if isinstance(value, list):
        return [tensor_tree(item, device, memo) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError('unsupported stateful object in last4 observation cache: ' + type(value).__name__)


@torch.inference_mode()
def capture_language_input(prefix, row):
    """Cache observed embeddings and native masks before the language stack.

    Qwen3.5 prepares one mask per attention kind and shares the remaining
    decoder arguments. Capture both kinds, then end the frozen forward at the
    first full-attention block instead of computing the unused language stack.
    """
    scene = scene_from_record(row)
    data = prefix.processor(scene, with_reasoning=False, device=prefix.device)
    layers = prefix.model.language_model.layers
    layer_types = prefix.model.language_model.config.layer_types
    first = {kind: layer_types.index(kind) for kind in set(layer_types)}
    last_capture = max(first.values())
    packet = {'schema': LANGUAGE_INPUT_SCHEMA, 'base_checkpoint': prefix.checkpoint,
              'token': row['token'], 'source_partition': row['partition'],
              'cut_layer': 0, 'ego': torch.from_numpy(scene.ego_status),
              'input_ids': data['input_ids'].cpu(),
              'image_grid_thw': data['image_grid_thw'].cpu()}
    memo = {}; captured = {}; handles = []

    def hook(index, kind):
        def collect(module, args, kwargs):
            if (len(args) != 1 or kwargs.get('past_key_values') is not None
                    or kwargs.get('use_cache') not in (None, False)):
                raise ValueError('language input capture requires a stateless observed forward')
            if index == 0:
                packet['hidden_input'] = tensor_tree(args[0], 'cpu', memo)
            captured[kind] = tensor_tree(kwargs, 'cpu', memo)
            if index == last_capture:
                raise _ObservedCutCaptured
        return collect

    try:
        for kind, index in first.items():
            handles.append(layers[index].register_forward_pre_hook(hook(index, kind), with_kwargs=True))
        try:
            prefix.model(input_ids=data['input_ids'], pixel_values=data['pixel_values'],
                         image_grid_thw=data['image_grid_thw'],
                         mm_token_type_ids=(data['input_ids'] == prefix.config.vlm_config.image_token_id).long(),
                         use_cache=False)
        except _ObservedCutCaptured:
            pass
    finally:
        for handle in handles:
            handle.remove()
    if 'hidden_input' not in packet or set(captured) != set(layer_types):
        raise RuntimeError('the observed forward did not expose all native language inputs')
    packet['layer_kwargs'] = [captured[kind] for kind in layer_types]
    return packet


@torch.inference_mode()
def capture_last1(prefix, row):
    """Stop the original observed-only forward immediately before layer31."""
    scene = scene_from_record(row)
    data = prefix.processor(scene, with_reasoning=False, device=prefix.device)
    packet = {'schema': LAST1_SCHEMA, 'base_checkpoint': prefix.checkpoint,
              'token': row['token'], 'source_partition': row['partition'],
              'cut_layer': 31, 'ego': torch.from_numpy(scene.ego_status),
              'input_ids': data['input_ids'].cpu(),
              'image_grid_thw': data['image_grid_thw'].cpu()}

    def collect(module, args, kwargs):
        if (len(args) != 1 or kwargs.get('past_key_values') is not None
                or kwargs.get('use_cache') not in (None, False)):
            raise ValueError('observed input capture requires a stateless decoder forward')
        memo = {}
        packet['hidden_input'] = tensor_tree(args[0], 'cpu', memo)
        packet['layer_kwargs'] = [tensor_tree(kwargs, 'cpu', memo)]
        raise _ObservedCutCaptured

    handle = prefix.model.language_model.layers[31].register_forward_pre_hook(collect, with_kwargs=True)
    try:
        try:
            prefix.model(input_ids=data['input_ids'], pixel_values=data['pixel_values'],
                         image_grid_thw=data['image_grid_thw'],
                         mm_token_type_ids=(data['input_ids'] == prefix.config.vlm_config.image_token_id).long(),
                         use_cache=False)
        except _ObservedCutCaptured:
            pass
    finally:
        handle.remove()
    if 'hidden_input' not in packet:
        raise RuntimeError('the observed forward did not reach language layer31')
    return packet


def capture_last4(prefix, row):
    scene = scene_from_record(row); data = prefix.processor(scene, with_reasoning=False, device=prefix.device)
    packet = {'schema': SCHEMA, 'base_checkpoint': prefix.checkpoint, 'token': row['token'],
              'source_partition': row['partition'], 'cut_layer': 28, 'layer_kwargs': [None] * 4,
              'ego': torch.from_numpy(scene.ego_status), 'input_ids': data['input_ids'].cpu(), 'image_grid_thw': data['image_grid_thw'].cpu()}
    memo = {}; handles = []
    def hook(index):
        def collect(module, args, kwargs):
            if len(args) != 1 or kwargs.get('past_key_values') is not None or kwargs.get('use_cache') not in (None, False):
                raise ValueError('last4 cache requires the stateless original decoder interface')
            if index == 0:
                packet['hidden_input'] = tensor_tree(args[0], 'cpu', memo)
            packet['layer_kwargs'][index] = tensor_tree(kwargs, 'cpu', memo)
        return collect
    try:
        for index in range(4):
            handles.append(prefix.model.language_model.layers[28 + index].register_forward_pre_hook(hook(index), with_kwargs=True))
        with torch.inference_mode():
            output = prefix.model(input_ids=data['input_ids'], pixel_values=data['pixel_values'], image_grid_thw=data['image_grid_thw'],
                                  mm_token_type_ids=(data['input_ids'] == prefix.config.vlm_config.image_token_id).long(), use_cache=False)
            reference = pool_prefix(output.last_hidden_state, data['input_ids'], data['image_grid_thw'],
                                    prefix.config.vlm_config.image_token_id, prefix.config.image_spatial_merge_size)
    finally:
        for handle in handles:
            handle.remove()
    if 'hidden_input' not in packet or any(item is None for item in packet['layer_kwargs']):
        raise ValueError('not all four original decoder argument sets were captured')
    return packet, reference


def replay_last4(prefix, packet):
    if packet['schema'] != SCHEMA or packet['base_checkpoint'] != prefix.checkpoint or packet['cut_layer'] != 28:
        raise ValueError('frozen-prefix cut identity differs')
    values = tensor_tree(packet, prefix.device)
    hidden = values['hidden_input']
    for index, kwargs in enumerate(values['layer_kwargs']):
        hidden = prefix.model.language_model.layers[28 + index](hidden, **kwargs)
    hidden = prefix.model.language_model.norm(hidden)
    feature = differentiable_pool_prefix(hidden, values['input_ids'], values['image_grid_thw'],
                                         prefix.config.vlm_config.image_token_id, prefix.config.image_spatial_merge_size)
    feature.update(token=packet['token'], ego=packet['ego'], source_partition=packet['source_partition'])
    return feature
