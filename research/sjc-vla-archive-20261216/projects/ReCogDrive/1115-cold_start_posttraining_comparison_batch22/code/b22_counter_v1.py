"""Batch21 counting convention; JSON-safe shape arguments, explicit exclusions."""
from b21_flop_counter_v4 import CounterMode as Previous
import math

def safe_metadata(x):
    if isinstance(x,float) and not math.isfinite(x):return str(x)
    if isinstance(x,dict):return {k:safe_metadata(v) for k,v in x.items()}
    if isinstance(x,list):return [safe_metadata(v) for v in x]
    if isinstance(x,tuple):return [safe_metadata(v) for v in x]
    return x

class CounterMode(Previous):
    def result(self):
        result=super().result()
        # E.g. clamp(..., max=inf) is a legitimate operator parameter, not a
        # nonfinite loss or tensor. Serialize it as descriptive metadata only.
        result['shapes']=safe_metadata(result['shapes'])
        return result
