"""Filter by the closed bounding box of every finite query point, then apply the identical strict predicate."""

import numpy as np
from shapely.geometry import box
import shapely.vectorized
from navsim.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import (
    PDMDrivableMap,
)

raw = PDMDrivableMap.points_in_polygons


def nearby(self, points):
    a = points.reshape(-1, 2)
    if points.shape[-1] != 2 or not len(a) or not np.isfinite(a).all():
        return raw(self, points)
    x, y = a[:, 0], a[:, 1]
    bounds = (x.min(), y.min(), x.max(), y.max())
    if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
        return raw(self, points)
    # Reuse existing tree, retain original polygon ordering in the output.
    keep = self._str_tree.query(box(*bounds))
    out = np.zeros((len(self._geometries), len(a)), dtype=bool)
    for i in keep:
        out[i] = shapely.vectorized.contains(self._geometries[i], x, y)
    return out.reshape((len(self._geometries),) + points.shape[:-1])
