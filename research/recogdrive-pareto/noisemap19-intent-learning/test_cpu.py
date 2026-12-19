"""CPU-only tests. Generated arrays below are fixtures, never driving evidence."""
import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from audit import audit
import cache8
from evaluate8 import evaluate, requests, summarize
from maneuvers import classify, prepare, encoding, select, router_targets, fit_gaussians, allocate
from report import summary


def library():
    a = np.zeros((8, 8, 3))
    steps = np.full((8, 8), 2.)
    steps[0] = .7
    steps[2, 4:] = 3.
    steps[3, 4:] = 1.
    a[..., 0] = np.cumsum(steps, 1)
    a[..., 2] = np.deg2rad([34, 0, 0, 0, 8, 20, -8, -20])[:, None]
    return a


def fixture(n=6):
    p = library()
    items = [dict(p=p, track=p, score=np.ones((8, 7)), row=dict(idx=i),
                  gt=p[1], natural=True, log=str(i//2)) for i in range(n)]
    prepare(items)
    return items


class Check(unittest.TestCase):
    def test_archive(self):
        for name in ("bridge", "cache8", "dit", "evaluate8", "train8", "report", "maneuvers"):
            ast.parse(Path(__file__).with_name(name + ".py").read_text())
        cache8._test()
        self.assertEqual(audit(), json.loads(Path(__file__).with_name("derived.json").read_bytes()))

    def test_labels(self):
        a = library()
        np.testing.assert_array_equal(classify(a), np.arange(8))
        a[0, :, 0] = np.linspace(1, 6, 8)  # exactly 5 m displacement, not a stop
        a[2, 4:, 0] = 8 + 2.25*np.arange(1, 5)
        a[3, 4:, 0] = 8 + 1.75*np.arange(1, 5)
        a[4, :, 2] = np.deg2rad(4.5)
        a[6, :, 2] = np.deg2rad(-4.5)
        np.testing.assert_array_equal(classify(a), [5, 1, 1, 1, 1, 5, 1, 7])
        self.assertEqual(classify(a[:0]).size, 0)

    def test_prior_and_dropout(self):
        p = fit_gaussians(fixture())
        self.assertFalse(p["fallback"].any())
        a, m, s = encoding([1, 4, -1], "joint", p)
        np.testing.assert_array_equal(a.sum(1), [1, 1, 0])
        self.assertGreater(np.linalg.norm(m[0]-m[1]), 0)
        np.testing.assert_array_equal(m[-1], 0)
        np.testing.assert_array_equal(s[-1], 1)
        self.assertTrue(np.all(s > 0))
        np.testing.assert_array_equal(encoding([2], "prior", p)[0], 0)
        np.testing.assert_array_equal(encoding([2], "intent", p)[1], 0)
        for q in (fit_gaussians(fixture(1)), fit_gaussians(fixture(), beta=0)):
            np.testing.assert_array_equal(q["loc"], 0)
            np.testing.assert_array_equal(q["std"], 1)

    def test_balance_and_missing(self):
        data = fixture()
        r = data[0]
        rng = np.random.default_rng(2)
        order = rng.permutation(8)
        self.assertEqual(len({select(r, "balanced", j, rng, order)[1] for j in range(8)}), 8)
        np.testing.assert_allclose(router_targets(data), 1/8)
        for k in ("p", "track", "score"):
            r[k] = r[k][:0]
        prepare(data)
        self.assertEqual(select(r, "multi", 1, rng, [])[1], -1)
        self.assertEqual(router_targets(data)[0, 1], 1.)

    def test_budgets(self):
        p = np.array([.5, .25, .15, .04, .02, .02, .01, .01])
        ids, keys = requests(p, True)
        self.assertEqual(len(ids), 57)
        self.assertEqual(len(set(keys[1:9])), 1)
        self.assertEqual(len(set(keys[9:25])), 16)
        np.testing.assert_array_equal(keys[9:25], keys[25:41])
        np.testing.assert_array_equal(np.bincount(allocate(p)), [9, 4, 3])

    def test_pair_and_report(self):
        items = fixture()
        prior = fit_gaussians(items)
        def gen(row, code, keys):
            return library()[code[0].argmax(1)]
        def replay(rows, plans):
            g = np.ones(len(rows))
            return dict(track=plans, F=g.astype(bool), NC=g, PDMS=g)
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "options.json").write_text(json.dumps(dict(seed=1, arms="intent,multi", budgets=True)))
            np.savez(path / "eval.npz", natural=np.ones(len(items), bool), group=np.arange(6)//2)
            for arm, expected in (("intent", 1.), ("multi", 0.)):
                vals, trace = evaluate(items, router_targets(items), arm, prior, gen, replay, True)
                np.testing.assert_array_equal(vals["pair"], expected)
                r = summarize(items, vals, trace)
                self.assertEqual(r["natural"]["pair"]["mean"], expected)
                (path/arm).mkdir()
                np.savez(path/arm/"per_frame.npz", **vals)
            report = summary([path])
            self.assertEqual(report["contrasts"]["intent-multi"]["pair"]["mean"], 1)
            json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
