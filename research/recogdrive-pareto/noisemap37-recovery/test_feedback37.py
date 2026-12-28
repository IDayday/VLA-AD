"""NumPy-only synthetic tests. Run with R36 and R37 on PYTHONPATH."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "noisemap36-boundary"))
import feedback37 as fb

SCORER = "navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer"


def rect(x):
    return NS(centroid=NS(x=x, y=0.), exterior=NS(coords=[
        (x-2,-1), (x+2,-1), (x+2,1), (x-2,1), (x-2,-1)]))


class Frames:
    red_light_token = "red"
    collided_track_ids = ()
    unique_objects = {name: NS(box=NS(center=NS(heading=0.))) for name in ("a", "b")}

    def __getitem__(self, t):
        class Frame:
            tokens = ["a", "b"]

            def query(self, polys, predicate):
                # Actor a first seen behind, then would trigger if not blocked.
                # Actor b only occurs on a .3 second projection at t=.2.
                x = polys[0, 0, 0]
                if t == 1 and np.isclose(x, 0.) or t == 2 and np.isclose(x, 0.):
                    return [[0], [0]]
                if t == 5 and np.isclose(x, 3.):
                    return [[0], [1]]
                return [[], []]

            def __getitem__(self, token):
                return rect(6.8 if token == "b" else (-3.9 if t == 1 else 3.9))
        return Frame()


def scorer(k):
    return NS(_observation=Frames(), _states=np.zeros((k+1, 41, 11)),
              _ego_coords=np.zeros((k+1, 41, 5, 2)), _ego_areas=np.zeros((k+1, 41, 3)),
              _ttc_time_idcs=np.full(k+1, np.inf), _collision_time_idcs=np.full(k+1, np.inf),
              _config=NS(stopped_speed_threshold=.005), proposal_sampling=NS(interval_length=.1))


class FeedbackTests(unittest.TestCase):
    def test_components_and_unresolved(self):
        q = scorer(6)
        scores = np.ones((6, 9))
        scores[0, 1:6] = 0.
        scores[1, 2:6] = 0.
        scores[2, 3:6] = 0.
        scores[3, 3] = 0.
        scores[4, 3] = scores[4, 5] = 0.
        q._states[1, 0, 2] = .42
        with patch("replay36.fault_times", return_value=[[]]*6), \
             patch.object(fb, "_road_target", return_value=(2, 0, [0., 0.])), \
             patch.object(fb, "_progress_target", return_value=(40, 0, [0., 2.])):
            out = fb._attribute(q, scores, np.zeros((6, 40, 5)))
        self.assertEqual(out["kind"].tolist(),
                         ["NC", "DAC", "TTC", "progress", "comfort", "unlocalized"])
        self.assertEqual(out["valid"].tolist(), [False]*3 + [True] + [False]*2)
        self.assertEqual(out["yaw"], .42)
        assert_allclose(out["time"], [0, 0, 0, 4, 0, 0])
        assert_allclose(out["normal"][3], [0., 1.])
        assert_allclose(out["normal"][~out["valid"]], 0)

    def test_nc_first_tick_and_shape(self):
        q = scorer(1)
        tr = np.tile([0., 0., 0., 4., 2.], (40, 1))
        q._collision_time_idcs[1] = 0
        self.assertIsNone(fb._fault_target(q, 1, tr, [("a", 1)]))
        q._collision_time_idcs[1] = 2
        self.assertIsNone(fb._fault_target(q, 1, tr, [("a", 2)]))
        t, lead, axis = fb._fault_target(q, 1, tr, [("a", 1)])
        self.assertEqual((t, lead), (2, 0))
        assert_allclose(axis, [-1., 0.])
        self.assertIsNone(fb._contact(tr[1], rect(15.)))
        self.assertIsNone(fb._contact(tr[1], NS(exterior=NS(coords=np.ones((4, 2))))))

    def test_first_road_failure_and_progress_tangent(self):
        q = scorer(1)
        q._ego_areas[1, 7:, 1] = True
        q._ego_coords[1, 7, :, 1] = [-1., .1, .4, -.2, 0.]
        q._drivable_area_map = NS(get_indices_of_map_type=lambda _: [0],
                                  _geometries=[object()])
        q._centerline = NS(linestring=NS(
            project=lambda p: p[0], length=10.,
            interpolate=lambda x: NS(x=x, y=x*2)))
        mock = NS(EgoAreaIndex=NS(NON_DRIVABLE_AREA=1),
                  SemanticMapLayer=NS(ROADBLOCK=0, INTERSECTION=1,
                                      DRIVABLE_AREA=2, CARPARK_AREA=3))
        # Toy road is y <= 0. Projection onto it keeps x fixed.
        sh = NS(points=lambda xy: xy, Point=lambda x, y: (x, y),
                distance=lambda points, shapes: np.maximum(0., points[..., 1]))
        ops = NS(nearest_points=lambda pt, _: (pt, NS(x=pt[0], y=0.)))
        with patch.dict(sys.modules, {SCORER: mock, "shapely": sh, "shapely.ops": ops}):
            tick, _, axis = fb._road_target(q, 1)
            self.assertEqual(tick, 7)
            assert_allclose(axis, [0., -.4])
            q._ego_areas[1, 0, 1] = True
            self.assertIsNone(fb._road_target(q, 1))
            self.assertIsNone(fb._progress_target(q, 1))
            q._ego_coords[1, -1, -1, 0] = 5.
            tick, _, direction = fb._progress_target(q, 1)
            self.assertEqual(tick, 40)
            assert_allclose(direction, [.1, .2])

    def test_ttc_uses_prediction_tick_and_actor_projection(self):
        q = scorer(1)
        q._states[1, :, 3] = 10.
        q._ttc_time_idcs[1] = 2.
        q._drivable_area_map = NS(is_in_layer=lambda *a, **kw: False)
        mock = NS(creation=NS(polygons=lambda arr: arr),
                  EgoAreaIndex=NS(MULTIPLE_LANES=0, NON_DRIVABLE_AREA=1),
                  SemanticMapLayer=NS(INTERSECTION=3),
                  StateSE2=lambda x, y, h: NS(x=x, y=y, point=None),
                  is_agent_ahead=lambda rear, actor: actor.x > rear.x,
                  is_agent_behind=lambda rear, actor: actor.x < rear.x)
        tr = np.tile([0., 0., 0., 4., 2.], (1, 40, 1))
        scores = np.ones((1, 9))
        scores[0, 4] = 0.
        with patch.dict(sys.modules, {SCORER: mock}):
            data = fb._attribute(q, scores, tr)
            q._ttc_time_idcs[1] = 3.
            mismatch = fb._attribute(q, scores, tr)
        assert_allclose(data["normal"], [[-1., 0.]])
        assert_allclose(data["time"], [.2])
        assert_allclose(data["lead"], [.3])
        self.assertTrue(data["valid"][0])
        self.assertFalse(mismatch["valid"][0])
        assert_allclose(tr[0, :, :2], 0)


if __name__ == "__main__":
    unittest.main()
