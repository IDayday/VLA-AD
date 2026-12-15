"""Also count inference composite Linear/SDPA and expose fused-attention scalar estimates."""
import math
from b21_flop_counter_v3 import CounterMode as Previous
from b21_flop_counter_v1 import shape_tree


class CounterMode(Previous):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func._overloadpacket)
        kwargs = kwargs or {}
        if name in ['aten.linear', 'aten.scaled_dot_product_attention']:
            out = func(*args, **kwargs)
            self.calls[name] += 1
            if name not in self.shapes:
                self.shapes[name] = dict(inputs=shape_tree(args), outputs=shape_tree(out))
            if name == 'aten.linear':
                self.exact[name] += 2 * out.numel() * args[0].shape[-1]
                bias = args[2] if len(args) > 2 else kwargs.get('bias')
                if bias is not None:
                    self.estimates['composite_linear_bias'] += out.numel()
            else:
                query, key, value = args[:3]
                assert query.ndim == key.ndim == value.ndim == 4
                assert query.shape[:2] == key.shape[:2] == value.shape[:2]
                positions = math.prod(query.shape[:3]) * key.shape[-2]
                self.exact[name] += 2 * positions * (query.shape[-1] + value.shape[-1])
                self.estimates['fused_SDPA_scale_softmax_estimate'] += 6 * positions
            return out
        out = super().__torch_dispatch__(func, types, args, kwargs)
        if name.startswith('aten._scaled_dot_product_') and 'attention' in name:
            backward = name.endswith('_backward')
            query, key = args[1:3] if backward else args[:2]
            assert query.ndim == key.ndim == 4
            positions = math.prod(query.shape[:3]) * key.shape[-2]
            self.estimates['fused_SDPA_backward_recompute_and_pointwise_estimate' if backward
                           else 'fused_SDPA_scale_softmax_estimate'] += (11 if backward else 6) * positions
        if name in ['aten.to', 'aten.type_as', 'aten.flatten', 'aten.chunk', 'aten.dropout'] and self.unknown[name]:
            # eval() dropout is identity; the other composite wrappers are copies/views.
            self.unknown[name] -= 1
            self.excluded[name] += 1
        return out

    def result(self):
        value = super().result()
        value.update(inference_composite_Linear_and_SDPA_covered=True,
            fused_SDPA_pointwise_estimate_convention='6 per score position forward; 11 backward including recomputed softmax; scalar arithmetic estimate, not hardware instruction count',
            nonzero_dropout_not_supported_by_this_eval_probe=True)
        return value
