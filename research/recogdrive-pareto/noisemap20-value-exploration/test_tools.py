import unittest
from unittest.mock import patch
import json
import cache_checks
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from cache_checks import separate, paired, state
from switch_value import targets, route, save


class Checks(unittest.TestCase):
    def test_schedules(self):
        scores = np.ones((4,7))
        scores[0,4] = 0
        a = dict(mask=np.array([1,1,0]), G0=np.array([0,1,2]), G1=np.array([1,3,2]))
        d = separate(a, scores)
        np.testing.assert_array_equal(d['repair'], [1,1,2])
        np.testing.assert_array_equal(d['refresh'], [0,3,2])
        a['mask'][1] = 0
        with self.assertRaises(ValueError):
            separate(a, scores)

    def test_retention(self):
        a = np.ones((2,2,9))
        a[...,8] = 0
        a[0,1,0] = .80
        a[1,0,7] = 0
        a[1,1,8] = 1
        old = state(a, 0, .9)
        np.testing.assert_array_equal(old, [[3,2],[0,1]])
        v = paired(old, np.array([[2,3],[3,1]]), np.array([1,2]))
        self.assertEqual((v['lost'],v['gained'],v['retained']), (1,2,0))
        empty = paired(old*0, old, np.array([1,2]))
        self.assertIsNone(empty['ci95'])

    def test_small_archive(self):
        with TemporaryDirectory() as folder, patch.object(cache_checks, 'ROOT', Path(folder)):
            root = Path(folder)
            (root/'frozen').mkdir()
            p = root/'frozen/panel-0.npz'
            names = ['D0','FullFP','H3']
            routes = np.array([[0,1,2],[1,2,3]])
            ids = np.array([3,4])
            np.savez(p, logs=[1,2], ids=ids, route=routes, keys=[9,10], routes=names,
                     control=np.insert(np.tile(np.arange(8),(2,18)),16,0,axis=1))
            sha = cache_checks.digest(p)
            meta = [dict(frozen=sha, routes=names, keys=[9,10])]
            (root/'frozen/index.json').write_text(json.dumps(meta))
            (root/'controls/2/60').mkdir(parents=True)
            for name in ['G0','G1','G2']:
                path = root/f'g19/eval/60/{name}/score-0.npz'
                path.parent.mkdir(parents=True)
                y = np.ones((2,151,9))
                y[:,:16,8] = np.tile(np.arange(8),2)
                y[:,81:145,8] = np.tile(np.arange(8),8)
                y[:,145:,8] = routes.repeat(2,axis=1)
                if name == 'G2':
                    y[:,0,0] = .88
                    y[:,147,7] = 0
                np.savez(path, ids=ids, y=y, weights=name, frozen=sha)
                ref = dict(meta=dict(weights=name,score_file=cache_checks.digest(path)))
                (root/f'controls/2/60/{name}.json').write_text(json.dumps(ref))
            d = cache_checks.panel(root,0)['G2-G0']
            self.assertEqual(d['requested8_90']['lost'],2)
            self.assertEqual(d['requested8_80']['lost'],0)
            self.assertEqual(d['best_of_10_state_90']['lost'],0)
            self.assertEqual(d['FullFP_90']['lost'],2)
            self.assertEqual(d['H3_90']['lost'],0)

    def test_targets_and_routing(self):
        a = np.ones((2,3,8,9))
        a[...,8] = np.arange(8)
        a[0,0,2,[0,2,7]] = 0
        a[1,:,0,8] = 3
        base = np.array([1,5])
        x = targets(a, base)
        np.testing.assert_allclose(x[0,2], np.array([-1,-1,-1,-1,-1,1,1,1,1])/3)
        np.testing.assert_array_equal(x[np.arange(2), base], 0)
        self.assertEqual(x[1,0,7], 1)
        cfg = dict(min_gain=.01, max_fail=.02, max_dac=.02, max_old_high_loss=.02, penalty=1)
        x[0,2,0] = .9
        x[1,0,0] = .99
        x[1,1,0] = .1
        np.testing.assert_array_equal(route(x, base, **cfg), [1,1])
        with TemporaryDirectory() as folder:
            p, q, u = [Path(folder)/n for n in ('p.npz','q.npz','u.npz')]
            np.savez(p, row=[45,2], score=np.pad(a.reshape(2,24,9),((0,0),(0,1),(0,0))),
                     sha='checkpoint')
            np.savez(q, row=[2,45], base=base[::-1], sha='checkpoint')
            np.savez(Path(folder)/'train-0.npz', row=[2,45], sha='checkpoint',
                     keys=[631107,631117,631127], pi=np.eye(8)[base[::-1]])
            save(p,folder,Path(folder)/'native.npz')
            with np.load(Path(folder)/'native.npz') as d:
                np.testing.assert_array_equal(d['base'],base)
            save(p,q,u)
            with np.load(u) as d:
                np.testing.assert_array_equal(d['base'],base)
                np.testing.assert_array_equal(d['targets'],targets(a,base))
            with self.assertRaises(FileExistsError):
                save(p,q,u)
            np.savez(q, row=[2,45], base=base[::-1], sha='other')
            with self.assertRaises(ValueError):
                save(p,q,u)


if __name__ == '__main__':
    unittest.main()
