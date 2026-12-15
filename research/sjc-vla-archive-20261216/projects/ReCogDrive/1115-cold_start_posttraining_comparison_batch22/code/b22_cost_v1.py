"""Production call-count expansion of short, actual-shape graph calibration."""
from b22_common_v1 import *

def train_flops(kind,counts):
    cfg=read(ROOT/'acceptance/TRAINING_FLOPS_CALIBRATION_V1.json')['rows'][kind]
    entries=cfg['entries'];matrix=0.;scalar=0.
    for name,count in [('scene_forward_backward',counts['executed_scene_calls']),('gradient_clip',counts['clip_calls']),('optimizer',counts['optimizer_updates'])]:
        row=entries[name];assert not row['formula_errors']
        matrix+=row['registered_kernel_FLOPs']*count;scalar+=row['estimated_scalar_FLOPs']*count
    if kind=='GRPO':
        row=entries['anchors'];n=entries['anchor_count']
        matrix+=row['registered_kernel_FLOPs']*counts['anchor_calls']/n
        scalar+=row['estimated_scalar_FLOPs']*counts['anchor_calls']/n
    # GradScaler's unscale and finite comparisons; these are scalar estimates,
    # not a replacement for the registered native forward/backward graph.
    scalar+=2*cfg['trainable_parameters']*counts['clip_calls']+counts['executed_scene_calls']
    return dict(registered_FLOPs=matrix,estimated_scalar_FLOPs=scalar,total_FLOPs=matrix+scalar,
                PFLOPs=(matrix+scalar)/1e15,counts=counts,
                source=ref(ROOT/'acceptance/TRAINING_FLOPS_CALIBRATION_V1.json'),not_hardware_measured=True)
