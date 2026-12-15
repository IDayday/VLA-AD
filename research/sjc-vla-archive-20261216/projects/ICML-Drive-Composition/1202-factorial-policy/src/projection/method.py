"""Endpoint-preserving cubic interventions on the difference between frozen action heads."""
import numpy as np


def projected(update, initial_derivative, degree=3):
    """Fit a polynomial to poses in normalized time with fixed endpoints and initial twist."""
    n = len(update)
    u = np.arange(1,n+1,dtype=float)[:,None]/n
    linear = np.asarray(initial_derivative, dtype=float)[None,:] * (0.5*n)
    base = u*linear + u*u*(update[-1]-linear)
    if degree == 2:
        return base
    basis = u*u*(1-u)
    return base + basis * (basis.T@(update-base) / np.sum(basis*basis))


def bank(a,b,twist):
    raw_a,raw_b = np.array(a,dtype=float),np.array(b,dtype=float)
    a,b = raw_a.copy(),raw_b.copy()
    if a.shape != (8,3) or b.shape != a.shape or np.shape(twist) != (3,):
        raise ValueError("expected two 4-second 2 Hz pose arrays and a body-frame initial twist")
    for p in (a,b):
        p[:,2] = np.unwrap(np.r_[0.,p[:,2]])[1:]
    d = b-a
    zero = np.zeros(3)
    low = projected(d,zero)
    # Unconstrained initial twist control: fit a cubic with fixed origin and final pose.
    u = np.arange(1,9)[:,None]/8
    basis = np.column_stack([u*(1-u), u*u*(1-u)])
    free_rl = u*b[-1]+basis@np.linalg.lstsq(basis,b-u*b[-1],rcond=None)[0]
    plans = {"aa":a, "bb":b, "low":a+low, "high":b-low, "endpoint":a+projected(d,zero,degree=2),
             "rlsmooth":projected(b,twist), "il_low":projected(a,twist), "mid":(a+b)/2, "free_rl":free_rl}
    for p in plans.values():
        p[:,2] = np.arctan2(np.sin(p[:,2]),np.cos(p[:,2]))
        if not np.isfinite(p).all():
            raise ValueError("nonfinite projection")
    # Identity controls retain exact archived floating point inputs, including angle representation.
    plans.update(aa=raw_a,bb=raw_b)
    return plans
