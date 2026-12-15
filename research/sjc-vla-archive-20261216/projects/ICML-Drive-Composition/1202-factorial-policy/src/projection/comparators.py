"""Single-head sensitivity checks following Zhu et al. (2026), Appendix B.4."""
import numpy as np
from operators import compose


def controls(b):
    b = np.asarray(b, dtype=float)
    x = np.vstack([np.zeros(3), b])
    smooth = x.copy()
    smooth[1:-1,:2] = (x[:-2,:2] + x[1:-1,:2] + x[2:,:2]) / 3
    # Smooth interior segment speeds, hold boundary speeds and preserve total arc length.
    ds = np.linalg.norm(np.diff(x[:,:2],axis=0),axis=1)
    speeds = ds.copy()
    speeds[1:-1] = (ds[:-2] + ds[1:-1] + ds[2:]) / 3
    interior = speeds[1:-1].sum()
    if interior>0:
        speeds[1:-1] *= ds[1:-1].sum()/interior
    clock = np.zeros_like(b)
    clock[:,0] = np.cumsum(speeds)
    return {"posavg":smooth[1:], "retime":compose(b,clock)}
