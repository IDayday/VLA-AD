import itertools
import json
from pathlib import Path
import unittest

import numpy as np

import audit
import curves
import grouping
import opportunity
import relabel
import signals


class Design(unittest.TestCase):
    def test_archive(self):
        def check(a, b):
            if isinstance(a, dict):
                self.assertEqual(set(a), set(b))
                for k in a:
                    check(a[k], b[k])
            elif isinstance(a, list):
                self.assertEqual(len(a), len(b))
                for x, y in zip(a, b):
                    check(x, y)
            elif a is None:
                self.assertIsNone(b)
            else:
                np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)
        r = audit.summary()
        check(r, json.loads(Path(__file__).with_name('derived.json').read_text()))
        self.assertEqual(r['events']['C2_witness_deploy']['any_hit'], 8)
        self.assertEqual(r['updates']['positive0.25_minus_random0.25']['changed_of_16_coins'], 1)

    def test_rare_signal(self):
        for p in (.5, .1, .01, .001, .0001):
            x = signals.binary_grpo(p)
            self.assertAlmostEqual(x['second'], (15/16)*p*(1-p))
            self.assertGreaterEqual(x['relative_variance']+1e-10, 1/x['chance']-1)

    def test_allocation(self):
        # Exhaustively verify the combinatorial bounds on 6 slots.
        for s in range(7):
            for l in range(7-s):
                z = list('S'*s+'L'*l+'O'*(6-s-l))
                for g in (2, 3):
                    values = [grouping.dual(z, np.array(p).reshape(-1, g))
                              for p in itertools.permutations(range(6))]
                    lo, hi = grouping.limits(z, g)
                    self.assertEqual((lo, hi), (min(values), max(values)))
                    for mode in ('iid', 'mix', 'separate', 'placebo'):
                        ix = grouping.assign(z, mode, 421, g)
                        np.testing.assert_array_equal(np.sort(ix.ravel()), np.arange(6))
                        if mode in ('mix', 'separate'):
                            self.assertEqual(grouping.dual(z, ix), hi if mode == 'mix' else lo)

    def test_gradients(self):
        rng = np.random.default_rng(7)
        a = rng.normal(size=(2, 16))+2
        lab = np.array([['S', 'L', 'L', 'FAIL', 'OTHER', 'unknown', 'S', 'S']*2,
                        ['S']*16])
        q = rng.normal(size=(2, 16, 5))
        vals = signals.coefficients(a, lab)
        pieces = {k: (v[:, :, None]*q).mean(1) for k, v in vals.items()}
        np.testing.assert_allclose(sum(pieces.values()), (a[:, :, None]*q).mean(1))
        x, y = lab[0] == 'S', lab[0] == 'L'
        expect = x.mean()*y.mean()*(a[0,x].mean()-a[0,y].mean())*(q[0,x].mean(0)-q[0,y].mean(0))
        np.testing.assert_allclose(pieces['SL'][0], expect)
        np.testing.assert_allclose(pieces['SL'][1], 0)
        self.assertGreater(np.linalg.norm(pieces['within_target'][1]), 0)

    def test_coin_integration(self):
        z = np.array([[1., -1.], [-1., 1.]])
        self.assertAlmostEqual(signals.four_way(z, [1., -1.], .5), -.25)
        self.assertAlmostEqual(signals.four_way(z, [1., 1.], 0.), 0)
        with self.assertRaises(ValueError):
            signals.four_way(z, [2., 1.], .1)

    def test_s1(self):
        y = np.tile([1., 5., 3., 3.], (2, 48))
        mask = np.ones_like(y, dtype=bool)
        z = dict(y=y, goal=np.array([[1.,5.]]*2), path=mask, same=mask,
                 old=y, official=np.ones((2,192,7)), speed=np.ones(2))
        w = next(r for r in relabel.measure(z, 'toy', False) if r['event'] == 'witness')
        self.assertEqual((w['both'], w['dual16'], w['max_dual16']), (2, 8, 8))
        self.assertEqual(next(relabel.spread(z, 'toy'))['reached_span'], 8)
        values = list(opportunity.analyze(z, 'toy'))
        self.assertEqual(len(values), 36)
        self.assertTrue(all(v['total_gap'] == 0 for v in values))

    def test_empirical_gap(self):
        keep = [True, False, False]
        u = [.1, .4, .9]
        cross, within = opportunity.empirical_gap(['a','a','b'], u, keep)
        self.assertAlmostEqual(cross, .5)
        self.assertAlmostEqual(within, .3)
        cross, within = opportunity.empirical_gap(['a']*3, u, keep)
        self.assertAlmostEqual(cross, 0.)
        self.assertAlmostEqual(within, .8)
        with self.assertRaises(ValueError):
            opportunity.empirical_gap(['a']*3, u, [False]*3)

    def test_curve(self):
        r = [dict(arm=a, seed=s, log=x, budget=t, value=t*(a == 'new')+x)
             for a in ('old','new') for s in range(3) for x in range(4) for t in (0,3,10)]
        z = curves.compare(r, 'new', 'old', 10)
        self.assertAlmostEqual(z['mean_area_difference']['mean'], 5.)
        self.assertAlmostEqual(z['final_difference']['mean'], 10.)
        with self.assertRaises(ValueError):
            curves.compare(r[1:], 'new', 'old', 10)
        with self.assertRaises(ValueError):
            curves.compare(r+r[:1], 'new', 'old', 10)


if __name__ == '__main__':
    unittest.main()
