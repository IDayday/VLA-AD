"""Exercise the numerical rules without simulation assets or model weights."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'implementation'))
from research_v35.fusion import prior
from research_v36.interpolate import positions
from research_v37.corridor_rule import scores

# A centre-only posterior must reproduce the single-route V35 rule.
rng = np.random.default_rng(42)
routes = rng.normal(size=(3, 5, 8, 3)).astype('float32')
proposals = rng.normal(size=(3, 64, 8, 3)).astype('float32')
world = rng.normal(size=(3, 64))
probs = np.zeros((3, 4, 5))
probs[:, :, 2] = 1
s = scores(proposals, world, probs, routes, 2.297)
expected = world + prior(proposals, routes[:, 2], 2.297)
for branch in range(4):
    np.testing.assert_allclose(s[:, branch], expected, rtol=0, atol=1e-12)
# A permutation of route labels cannot change a consistently relabeled posterior.
probs = rng.dirichlet(np.ones(5), size=(3, 4))
np.testing.assert_allclose(scores(proposals, world, probs, routes, 2.297),
                           scores(proposals, world, probs[:, :, ::-1], routes[:, ::-1], 2.297))
# Zero distance and repeated positions must stay finite and preserve final poses.
path = np.zeros((2, 8, 3), dtype='float32')
path[0, :, 0] = [0, 1, 2, 2, 2, 5, 6, 8]
lengths = np.zeros((2, 2, 8), dtype='float32')
lengths[0, 0] = 1
lengths[0, 1, 4:] = 2
out = positions(path, lengths)
assert np.isfinite(out).all()
np.testing.assert_array_equal(out[:, :, -1], np.repeat(path[:, None, -1], 2, axis=1))
np.testing.assert_allclose(out[..., 0], lengths.cumsum(-1))
print('Single-route equivalence, permutation invariance and endpoint checks passed.')
