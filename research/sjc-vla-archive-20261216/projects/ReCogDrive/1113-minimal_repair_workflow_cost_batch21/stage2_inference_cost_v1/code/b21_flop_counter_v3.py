"""Cover foreach in-place optimizer arithmetic and small embedding reductions."""
from b21_flop_counter_v2 import CounterMode as Previous,tensor_leaves

class CounterMode(Previous):
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        out=super().__torch_dispatch__(func,types,args,kwargs)
        name=str(func._overloadpacket)
        first=tensor_leaves(args[0]) if args else []
        size=sum(t.numel() for t in first if t.is_floating_point())
        if name in ['aten._foreach_norm','aten.linalg_vector_norm']:
            # V2 used a generic LayerNorm estimate; L2 norm is squares+sum+sqrt.
            self.estimates[name]-=8*size
            self.estimates[name]+=2*size
        if name.startswith('aten._foreach_') and name.endswith('_') and size:
            rates=[('addcmul',3),('addcdiv',3),('lerp',3),('mul',1),('div',1),('add',1),('sub',1)]
            rate=next((r for key,r in rates if key in name),None)
            if rate is not None and not tensor_leaves(out):
                self.excluded[name]-=1;self.estimates[name]+=rate*size
        if name=='aten.reciprocal' and size:
            self.unknown[name]-=1;self.estimates[name]+=size
        if name=='aten.embedding_dense_backward' and size:
            self.unknown[name]-=1;self.estimates[name]+=size
        if name in ['aten.unsqueeze','aten.squeeze','aten.repeat','aten.arange','aten.embedding'] and self.unknown[name]:
            self.unknown[name]-=1;self.excluded[name]+=1
        return out
    def result(self):
        value=super().result()
        for key in ['uncovered_operators','excluded_zero_arithmetic','estimates']:
            value[key]={k:v for k,v in value[key].items() if v}
        value.update(foreach_inplace_arithmetic_included=True,L2_norm_reductions_input_sized=True,
                     embedding_backward_scatter_add_estimated=True,
                     note='Registered matrix/attention formulas exact under published convention; scalar and optimizer estimates remain separately identified')
        return value
