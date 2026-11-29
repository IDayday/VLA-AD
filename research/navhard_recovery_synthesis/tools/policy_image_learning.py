"""Differentiable image-to-trajectory adaptation of the released FPD model.

The public wrapper is inference-only. Training calls its differentiable modules
directly and retains gradients through newly encoded images. Existing native
visual LoRA, visual projection, scene tokens, ego encoder, and trajectory modules
are optimized; scorer parameters and foundation vision weights stay fixed.
This is additional-supervision research, not the unreleased original training.
"""
from train_recovery import GENERATOR_PREFIXES, SCORER_PREFIXES, losses


def parameter_role(name):
    if name.startswith(SCORER_PREFIXES):
        return 'scorer'
    if name.startswith(GENERATOR_PREFIXES):
        return 'generator'
    if name.startswith('fpd_planner.hist_encoding.'):
        return 'ego_encoder'
    if name == 'fpd_planner.scene_embeds':
        return 'visual_adapter'
    if name.startswith(('fpd_planner.image_backbone.neck.',
                        'fpd_planner.image_backbone.compress_fc_layer.')):
        return 'visual_adapter'
    if name.startswith('fpd_planner.image_backbone.model.') and any(
            part in name for part in ['.linear_a_q.', '.linear_b_q.', '.linear_a_v.', '.linear_b_v.']):
        return 'visual_adapter'
    return 'foundation_frozen'


def configure_policy_training(model):
    roles = {name: parameter_role(name) for name, _ in model.named_parameters()}
    counts = {role: 0 for role in set(roles.values())}
    for name, parameter in model.named_parameters():
        role = roles[name]
        parameter.requires_grad_(role in ['visual_adapter', 'ego_encoder', 'generator'])
        counts[role] += parameter.numel()
    assert all(counts.get(role, 0) > 0 for role in
               ['visual_adapter', 'ego_encoder', 'generator', 'scorer', 'foundation_frozen'])
    model.train()
    # Preserve the fixed foundation's deterministic stochastic-layer behavior.
    # eval() does not disable autograd through its LoRA projections.
    model.fpd_planner.image_backbone.model.eval()
    model.fpd_planner.pos_embed.eval()
    model.fpd_planner.scorer_attention.eval()
    model.fpd_planner.scorer.eval()
    return counts


def image_generator_loss(model, features, teacher):
    assert 'image' in features and 'ego_status' in features
    assert 'scene_features' not in features and 'camera_feature' not in features
    scene = model.fpd_planner.encode_scene_features(features)
    assert scene.requires_grad, 'The image training graph was detached or inference mode is active'
    total, terms = losses(model, {'scene_features': scene,
                                 'ego_status': features['ego_status'], 'teacher': teacher}, 'G')
    assert total.requires_grad
    return total, terms
