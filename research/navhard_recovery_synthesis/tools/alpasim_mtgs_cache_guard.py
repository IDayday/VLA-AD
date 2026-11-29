"""Task-local fail-closed invalidation of AlpaSim MTGS actor-pose cache.

Install on an individual renderer after its final reset and calibration. Use
only with fixed assets/pose libraries and single-threaded, non-reentrant render
calls. This does not make absent actor assets or reconstruction causal.
"""
import hashlib
import struct

import numpy as np


def state_fingerprint(timestamp, agent_states):
    if not isinstance(agent_states,dict) or not all(isinstance(k,str) for k in agent_states):
        raise ValueError('agent states must be a dictionary with string IDs')
    h=hashlib.sha256()
    h.update(struct.pack('<q',int(timestamp)))
    for name in sorted(agent_states):
        key=name.encode('utf-8')
        value=np.asarray(agent_states[name],dtype='<f8')
        if value.shape != (6,) or not np.isfinite(value).all():
            raise ValueError(f'invalid 6-DoF agent state: {name}')
        h.update(struct.pack('<Q',len(key)));h.update(key);h.update(value.tobytes())
    return h.digest()


def install(renderer):
    """Invalidate existing geometry cache whenever any actor pose changes."""
    if getattr(renderer,'_task_pose_cache_guard_installed',False):
        raise RuntimeError('guard already installed on this renderer')
    if not hasattr(renderer,'_world_cache_key') or not callable(getattr(renderer,'update_world',None)):
        raise TypeError('expected initialized AlpaSim MTGS renderer')
    if not callable(getattr(renderer,'reset',None)):
        raise TypeError('expected renderer reset method')
    original=renderer.update_world
    last=[None]
    def guarded_update_world(timestamp,agent_states):
        fingerprint=state_fingerprint(timestamp,agent_states)
        if fingerprint != last[0]:
            renderer._world_cache_key=None
        try:
            original(timestamp=timestamp,agent_states=agent_states)
        except BaseException:
            renderer._world_cache_key=None
            last[0]=None
            raise
        last[0]=fingerprint
    renderer.update_world=guarded_update_world
    def reject_reset(*_args, **_kwargs):
        raise RuntimeError('create and calibrate a new renderer before reinstalling the guard')
    renderer.reset=reject_reset
    renderer._task_pose_cache_guard_installed=True
