import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import census37


class Census(unittest.TestCase):
    def test_direction_of_old_pairs(self):
        s = np.ones((2,4,2,9))
        s[0,0,1,0] = .70
        s[0,0,1,4] = 0.
        s[0,2,0,0] = .70
        x = census37.old_pairs(["P","I"],s)
        self.assertEqual(x["old_pair_n"].sum(),8)
        self.assertEqual(x["old_pair_down10"][3,0,4],1)
        self.assertEqual(x["old_pair_worse_safety"][3,0,4],1)
        self.assertEqual(x["old_pair_up10"][3,1,1],1)
        self.assertEqual(x["old_pair_n"][1].sum(),0)
        self.assertEqual(x["old_pair_flat"][0].sum(),4)

    def test_score_boundaries_and_gate_overlap(self):
        for dtype in (np.float32, np.float64):
            p = np.ones((8, 9), dtype=dtype)
            p[:, 0] = [0, .69, .7, .89, .9, .97, .99, 1]
            p[0, 1:3] = [0.5, 0.]
            p[3, 3] = .5
            p[4, 4] = 0.
            p[1, 5] = 0.
            v = census37.counters(p, [5, 4])
            np.testing.assert_array_equal(v["score_hist"][2], [2, 2, 1, 2, 1])
            for key, expected in dict(n=[1, 2, 8], fail=[0, 1, 2], low=[0, 0, 4],
                                      trigger=[0, 1, 5], all_ge97=[1, 0, 0],
                                      mixed_trigger=[0, 1, 1], low_only_progress=[0, 0, 1],
                                      low_only_comfort=[0, 0, 1]).items():
                np.testing.assert_array_equal(v[key], expected)
            self.assertAlmostEqual(v["spread_std_sq"].sum(), 8.)
            self.assertAlmostEqual(v["score_std_sq"].sum(), 8.)
            self.assertAlmostEqual(v["score_raw_abs"].sum(), v["spread_raw_abs"].sum())

    def test_plateau_and_scaling(self):
        p = np.ones((8, 9))
        v = census37.counters(p, [0, 1])
        self.assertEqual(v["spread_scenes"][0], 1.)
        self.assertEqual(v["score_std_sq"].sum(), 0.)
        self.assertEqual(v["trigger"].sum(), 0.)
        p[:4, 0], p[4:, 0] = .97, .98
        small = census37.counters(p, [2, 0])
        p[:4, 0], p[4:, 0] = .7, .9
        big = census37.counters(p, [2, 0])
        self.assertEqual(small["spread_all_ge97"][1], 1.)
        self.assertEqual(big["spread_any_trigger"][4], 1.)
        self.assertAlmostEqual(small["score_std_abs"].sum(), big["score_std_abs"].sum())
        self.assertAlmostEqual(small["score_raw_abs"].sum()*20, big["score_raw_abs"].sum())

    def test_shard_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/"old"/"private"
            target = Path(tmp)/"new"
            (source/"A10").mkdir(parents=True)
            np.savez(source/"panel.npz", rep_rows=[781204, 523482, 752957, 869364, 927567],
                     rep_log=[8, 9, 8, 9, 10])
            for row in (781204, 752957):
                np.savez(source/"A10"/f"{row}.npz", pilot_scores=np.ones((8, 9)),
                         top=[7, 6], other="NEVER_EXPORT")
            subprocess.run([sys.executable, "-B", str(Path(census37.__file__)),
                            "A10", "rep", "0"], check=True,
                           env=dict(os.environ, OUT36=str(source.parent), OUT37=str(target)))
            raw = gzip.decompress((target/"public/census/A10-rep-0.json.gz").read_bytes()).decode()
            report = json.loads(raw)
            self.assertNotIn("NEVER_EXPORT", raw)
            self.assertNotIn("781204", raw)
            self.assertEqual((report["rows"], report["present"], report["missing"]), (3, 2, 1))
            self.assertEqual(report["by_log"][0]["sums"]["n"], [2, 4, 16])
            self.assertEqual(report["by_log"][1]["missing"], 1)


if __name__ == "__main__":
    unittest.main()
