"""Opt-in experiment for exact reuse of the first 16 prompt blocks."""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from unittest.mock import patch

@contextmanager
def reuse_lower_prompt(model, prompt_width):
    layers = model.vlm.model.language_model.layers
    assert len(layers) == 32
    saved = []
    counters = {"captured": 0, "reused": 0}

    def wrap(index, forward):
        def apply(hidden_states, *args, **kwargs):
            if hidden_states.shape[1] != prompt_width:
                return forward(hidden_states, *args, **kwargs)
            cache = kwargs.get("past_key_values")
            if cache is None:
                raise ValueError("Expected the native generation cache during prompt prefill")
            if saved:
                if index == 15:
                    h, cached = saved[0]
                    cache.layers[:16] = deepcopy(cached)
                    counters["reused"] += 1
                    return h.clone()
                return hidden_states
            result = forward(hidden_states, *args, **kwargs)
            if index == 15:
                saved.append((result.detach().clone(), deepcopy(cache.layers[:16])))
                counters["captured"] += 1
            return result
        return apply

    with ExitStack() as stack:
        for i, layer in enumerate(layers[:16]):
            stack.enter_context(patch.object(layer, "forward", wrap(i, layer.forward)))
        yield counters
