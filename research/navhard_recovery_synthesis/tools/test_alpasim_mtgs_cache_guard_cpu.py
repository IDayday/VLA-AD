"""CPU regression for actor-pose-aware cache invalidation."""
import numpy as np
from alpasim_mtgs_cache_guard import install


class FakeRenderer:
    def __init__(self): self._world_cache_key=None;self.recomputes=0
    def reset(self): self._world_cache_key=None
    def update_world(self,timestamp,agent_states):
        key=(timestamp,frozenset(agent_states))
        if self._world_cache_key==key:return
        self._world_cache_key=key;self.recomputes+=1


r=FakeRenderer();install(r)
a={'ego':np.zeros(6),'car':np.zeros(6)}
b={'ego':np.zeros(6),'car':np.array([2.,0.,0.,0.,0.,0.])}
for s in [a,b,b,a]:r.update_world(1,s)
assert r.recomputes==3
before=r.recomputes;r.update_world(1,{'car':np.zeros(6),'ego':np.zeros(6)});assert r.recomputes==before
for dim in range(6):
    r.update_world(1,a)
    changed={'ego':np.zeros(6),'car':np.zeros(6)};changed['car'][dim]=dim+1
    before=r.recomputes;r.update_world(1,changed);assert r.recomputes==before+1
before=r.recomputes;r.update_world(2,changed);assert r.recomputes==before+1
before=r.recomputes;r.update_world(2,{'ego':np.zeros(6)});assert r.recomputes==before+1
for op in [lambda:install(r),lambda:r.reset()]:
    try:op()
    except RuntimeError:pass
    else:raise AssertionError('duplicate install or reset accepted')
try:r.update_world(1,{'car':np.array([float('nan')]*6)})
except ValueError:pass
else:raise AssertionError('nonfinite state accepted')
class FailOnce(FakeRenderer):
    def __init__(self): super().__init__();self.fail=True
    def update_world(self,timestamp,agent_states):
        super().update_world(timestamp,agent_states)
        if self.fail:self.fail=False;raise ValueError('injected failure')
f=FailOnce();install(f)
try:f.update_world(1,a)
except ValueError:pass
else:raise AssertionError('injected failure hidden')
f.update_world(1,a);assert f.recomputes==2
g=FailOnce();g.fail=False;install(g);g.update_world(1,a)
g.fail=True
try:g.update_world(1,b)
except ValueError:pass
else:raise AssertionError('injected B failure hidden')
g.update_world(1,a);assert g.recomputes==3
print('A-B-B-A, all six state dimensions, timestamp, membership, duplicate install, reset and nonfinite rejection: passed')
