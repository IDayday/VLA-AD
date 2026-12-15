"""Actual same-shape update graph times executed attempts, not GPU-h scaling."""
from b22_optsft_common_v1 import *
def train_flops(kind,counts,microbatch=4,backend='optimized'):
    assert kind=='SFT'
    p=ROOT/'acceptance/TRAINING_FLOPS_CALIBRATION_V1.json';probe=read(p)['rows'][str(0 if backend=='native' else microbatch)]
    assert counts['executed_scene_calls']==4*counts['clip_calls']
    matrix=0;scalar=0
    for key,n in [('local_four_scenes_forward_backward',counts['clip_calls']),('gradient_clip',counts['clip_calls']),('optimizer',counts['optimizer_updates'])]:
        r=probe['entries'][key];matrix+=r['registered_kernel_FLOPs']*n;scalar+=r['estimated_scalar_FLOPs']*n
    scalar+=probe['extra_AMP_unscale_and_comparisons_estimated_per_attempt']*counts['clip_calls']
    return dict(registered_FLOPs=matrix,estimated_scalar_FLOPs=scalar,total_FLOPs=matrix+scalar,
        PFLOPs=(matrix+scalar)/1e15,counts=counts,source=ref(p),microbatch=microbatch,backend=backend,
        actual_updated_graph_counts=True,not_hardware_measured=True)
