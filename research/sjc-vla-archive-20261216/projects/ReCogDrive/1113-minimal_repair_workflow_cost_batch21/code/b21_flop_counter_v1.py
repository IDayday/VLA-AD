"""Short-probe-only FLOPs: exact registered kernels plus explicit estimates.

Never enabled in the full production loop. Unknown operators stay visible.
One multiply-add is two FLOPs. Transcendentals are one scalar algorithmic op.
"""
from collections import Counter
import torch
from torch.utils.flop_counter import FlopCounterMode

def tensor_leaves(value):
    if isinstance(value,torch.Tensor):return [value]
    if isinstance(value,(list,tuple)):return [v for x in value for v in tensor_leaves(x)]
    if isinstance(value,dict):return [v for x in value.values() for v in tensor_leaves(x)]
    return []

def shape_tree(value):
    if isinstance(value,torch.Tensor):return dict(shape=list(value.shape),dtype=str(value.dtype),requires_grad=value.requires_grad)
    if isinstance(value,(list,tuple)):return [shape_tree(x) for x in value]
    if isinstance(value,dict):return {str(k):shape_tree(x) for k,x in value.items()}
    if isinstance(value,(str,int,float,bool)) or value is None:return value
    return type(value).__name__

class CounterMode(FlopCounterMode):
    def __init__(self):
        super().__init__(display=False)
        self.calls=Counter();self.estimates=Counter();self.excluded=Counter();self.unknown=Counter();self.shapes={}
    def _count_flops(self,packet,out,args,kwargs):
        name=str(packet);self.calls[name]+=1
        if name not in self.shapes:self.shapes[name]=dict(inputs=shape_tree(args),outputs=shape_tree(out))
        if packet in self.flop_registry:return super()._count_flops(packet,out,args,kwargs)
        leaves=tensor_leaves(out);floats=[t for t in leaves if t.is_floating_point()]
        if not floats:
            self.excluded[name]+=1;return out
        n=sum(t.numel() for t in floats)
        # Output copies, indexing and tensor bookkeeping have no floating arithmetic.
        movement=['view','reshape','detach','alias','clone','copy','empty','zeros','ones','as_strided','slice','select','split','unbind','cat','stack','expand','permute','transpose','contiguous','pin_memory','lift_fresh','index','gather','scatter','new_','_to_','to.dtype','t.default']
        if any(k in name for k in movement):self.excluded[name]+=1;return out
        if any(k in name for k in ['rand','bernoulli','normal','dropout']):self.unknown[name]+=1;return out
        weights=[('layer_norm_backward',12),('rms_norm',8),('layer_norm',8),('softmax_backward',4),('softmax',5),('gelu_backward',12),('gelu',10),('silu_backward',7),('silu',4),('sigmoid_backward',3),('sigmoid',4),('softplus_backward',5),('softplus',4),('binary_cross_entropy',10),('smooth_l1_loss',5),('mse_loss',3),('linalg_vector_norm',3),('norm',3),('logsumexp',4),('mean',2),('sum',1),('add',1),('sub',1),('mul',1),('div',1),('pow',1),('sqrt',1),('rsqrt',1),('exp',1),('log',1),('cos',1),('sin',1),('tanh',1),('neg',1),('abs',1),('clamp',1),('maximum',1),('minimum',1),('relu',1)]
        rate=next((v for k,v in weights if k in name),None)
        if rate is None:self.unknown[name]+=1
        else:self.estimates[name]+=int(n*rate)
        return out
    def result(self):
        exact=int(self.get_total_flops());estimated=sum(self.estimates.values())
        return dict(registered_kernel_FLOPs=exact,estimated_elementwise_FLOPs=estimated,
                    covered_FLOPs_including_estimates=exact+estimated,
                    estimate_convention='Output-element algebraic estimates; special functions count one scalar operation, not hardware cycles',
                    exact_registered={str(k):int(v) for k,v in self.flop_counts['Global'].items()},
                    estimates=dict(self.estimates),excluded_zero_arithmetic=dict(self.excluded),
                    uncovered_operators=dict(self.unknown),operator_calls=dict(self.calls),shapes=self.shapes,
                    not_full_hardware_measured_FLOPs=True,requires_operator_coverage_review_before_total_claim=True)
