"""Matched differences with shared recording-level bootstrap intervals."""
import numpy as np


def grouped(delta, labels, expected):
    _,indices=np.unique(labels,return_inverse=True)
    count=np.bincount(indices)
    if len(count)!=expected:
        raise ValueError("Unexpected recording roster")
    total=np.bincount(indices,weights=delta)
    rng=np.random.default_rng(270995)
    draws=rng.multinomial(len(count),np.full(len(count),1/len(count)),10_000)
    point=float(np.mean(delta))
    return {"difference":point,"ci95":np.quantile((draws@total)/(draws@count),[.025,.975]).tolist(),
            "recordings":len(count)}
