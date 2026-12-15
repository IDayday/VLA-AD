"""Cover this task's observed scalar operators; no production profiler overhead."""
from b22_counter_v1 import CounterMode as Previous
from b21_flop_counter_v1 import tensor_leaves
import math

class CounterMode(Previous):
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        out=super().__torch_dispatch__(func,types,args,kwargs)
        name=str(func._overloadpacket)
        if not self.unknown[name]:return out
        first=tensor_leaves(args[0]) if args else []
        n=sum(t.numel() for t in first if t.is_floating_point())
        if name in ['aten.full','aten.masked_fill','aten.masked_fill_','aten.where','aten.scalar_tensor','aten.unsqueeze_',
                    'aten.squeeze_','aten.normal_','aten.randn','aten.randn_like','aten.uniform_','aten.random_']:
            self.unknown[name]-=1;self.excluded[name]+=1
        elif name in ['aten.std','aten.var']:
            self.unknown[name]-=1;self.estimates[name]+=5*n
        elif name in ['aten.min','aten.max','aten.ceil_','aten.ceil','aten.floor']:
            self.unknown[name]-=1;self.estimates[name]+=n
        elif name=='aten.sort':
            dim=(args[1] if len(args)>1 and isinstance(args[1],int) else -1)
            width=first[0].shape[dim]
            self.unknown[name]-=1;self.estimates['comparison_sort_nlog2n_estimate']+=math.ceil(n*math.log2(max(2,width)))
        elif name=='aten.upsample_bicubic2d':
            m=sum(t.numel() for t in tensor_leaves(out) if t.is_floating_point())
            self.unknown[name]-=1;self.estimates['bicubic_output_32_scalar_ops_estimate']+=32*m
        return out
    def result(self):
        d=super().result();d['uncovered_operators']={k:v for k,v in d['uncovered_operators'].items() if v}
        d['RNG_and_tensor_selection_are_excluded_not_hardware_instructions']=True
        d['scalar_estimate_notes']='std/var 5 per input; comparisons separately estimated; sort n log2 n; bicubic 32 per output; RNG excluded as in G1 boundary'
        return d
