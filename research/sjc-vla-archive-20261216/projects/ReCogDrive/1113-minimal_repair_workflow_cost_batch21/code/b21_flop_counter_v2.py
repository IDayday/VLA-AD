"""Global dispatch counting without module hierarchy or Dynamo tracing.

Use only inside a short, process-local Dynamo-disable scope. Registered PyTorch
formulas count matrix/attention forward and backward. Scalar estimates and any
remaining omissions are explicitly separate, never hardware measurements.
"""
from collections import Counter
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import flop_registry
from b21_flop_counter_v1 import tensor_leaves,shape_tree

class CounterMode(TorchDispatchMode):
    def __init__(self):
        super().__init__();self.calls=Counter();self.exact=Counter();self.estimates=Counter()
        self.excluded=Counter();self.unknown=Counter();self.shapes={};self.formula_errors={}
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {};out=func(*args,**kwargs)
        packet=func._overloadpacket;name=str(packet);self.calls[name]+=1
        if name not in self.shapes:self.shapes[name]=dict(inputs=shape_tree(args),outputs=shape_tree(out))
        if packet in flop_registry:
            try:self.exact[name]+=int(flop_registry[packet](*args,**kwargs,out_val=out))
            except Exception as error:
                self.unknown[name]+=1;self.formula_errors[name]=repr(error)[:200]
            return out
        floats=[t for t in tensor_leaves(out) if t.is_floating_point()]
        source=[t for t in tensor_leaves(args) if t.is_floating_point()]
        if not floats:self.excluded[name]+=1;return out
        n=sum(t.numel() for t in floats);incoming=source[0].numel() if source else n
        movement=['view','reshape','detach','alias','clone','copy','empty','zeros','ones','as_strided','slice','select','split','unbind','cat','stack','expand','permute','transpose','contiguous','pin_memory','lift_fresh','index','gather','scatter','new_','_to_']
        if name in ['aten.t','aten.t_'] or any(k in name for k in movement):
            self.excluded[name]+=1;return out
        if any(k in name for k in ['rand','bernoulli','normal','dropout']):self.unknown[name]+=1;return out
        if 'norm' in name or 'softmax' in name:
            size=sum(t.numel() for t in source) if 'foreach' in name else incoming
            rate=12 if 'norm' in name and 'backward' in name else 8 if 'norm' in name else 4 if 'backward' in name else 5
            self.estimates[name]+=int(rate*size);return out
        if any(k in name for k in ['sum','mean','prod']) and 'logsumexp' not in name:
            self.estimates[name]+=int(max(0,incoming-n)+(n if 'mean' in name else 0));return out
        weights=[('gelu_backward',12),('gelu',10),('silu_backward',7),('silu',4),('sigmoid_backward',3),('sigmoid',4),('softplus_backward',5),('softplus',4),('binary_cross_entropy',10),('smooth_l1_loss',5),('mse_loss',3),('logsumexp',4),('addcmul',3),('addcdiv',3),('lerp',3),('add',1),('sub',1),('mul',1),('div',1),('pow',1),('sqrt',1),('rsqrt',1),('exp',1),('log',1),('cos',1),('sin',1),('tanh',1),('neg',1),('abs',1),('clamp',1),('maximum',1),('minimum',1),('relu',1),('threshold_backward',1)]
        rate=next((v for k,v in weights if k in name),None)
        if rate is None:self.unknown[name]+=1
        else:
            size=incoming if any(k in name for k in ['loss','logsumexp']) else n
            self.estimates[name]+=int(size*rate)
        return out
    def result(self):
        return dict(registered_kernel_FLOPs=sum(self.exact.values()),estimated_scalar_FLOPs=sum(self.estimates.values()),
            covered_FLOPs_including_estimates=sum(self.exact.values())+sum(self.estimates.values()),
            exact_registered=dict(self.exact),estimates=dict(self.estimates),excluded_zero_arithmetic=dict(self.excluded),
            uncovered_operators=dict(self.unknown),formula_errors=self.formula_errors,
            operator_calls=dict(self.calls),shapes=self.shapes,
            estimate_convention='Input-sized reductions/norms; output-sized pointwise; transcendental/comparison scalar estimates explicit',
            no_module_hierarchy_tracker=True,no_full_run_profiler=True,
            not_full_hardware_measured_FLOPs=True,operator_coverage_review_still_required=True)
