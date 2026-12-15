"""Exact frozen condition K/V reuse across repeated noise calls.

At most one strong-referenced input/result per linear projection is kept.
Holding the input prevents allocator-pointer reuse from becoming a false hit;
the version, shape, stride, dtype and device guard in-place/view changes.
No grad-enabled computation is cached. This is not batching or approximation.
"""


class CrossNoiseKV:
    def __init__(self, head):
        self.enabled = False
        self.values = {}
        self.hits = 0
        self.total_hits = 0
        self.misses = 0
        for name, module in head.model.named_modules():
            if not hasattr(module, 'to_k') or not hasattr(module, 'to_v'):
                continue
            for part in ('to_k', 'to_v'):
                layer = getattr(module, part)
                original = layer.forward
                identity = name + '.' + part

                def forward(x, _old=original, _identity=identity):
                    import torch
                    if not self.enabled or torch.is_grad_enabled() or x.ndim != 3 or x.shape[1] != 2800:
                        return _old(x)
                    key = (x.data_ptr(), tuple(x.shape), tuple(x.stride()), x._version, x.dtype, x.device)
                    prior = self.values.get(_identity)
                    if prior is not None and prior[1] == key:
                        self.hits += 1
                        self.total_hits += 1
                        return prior[2]
                    result = _old(x)
                    self.values[_identity] = (x, key, result)
                    self.misses += 1
                    return result

                layer.forward = forward

    def begin(self, enabled):
        self.enabled = enabled
        self.hits = 0

    def end(self):
        self.enabled = False
