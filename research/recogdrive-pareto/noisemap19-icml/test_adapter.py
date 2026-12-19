"""Exercise the read-only adapter with generated NPZ files. No private data."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import json

import numpy as np
import private_pairs as p


class ArchiveLayout(unittest.TestCase):
    def test_archive_layout(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            "RUN_ROOT": root, "NOISE_INPUT": root, "K": root
        }):
            self.exercise(Path(root))

    def exercise(self, root):
        src = p.HERE.parent / "noisemap19-results" / "src"
        with patch.object(sys, "path", [str(src), *sys.path]):
            import design as d
            import readfactor as f
        rr = [dict(token=str(i), idx=i, log=str(i)+"_1_2") for i in range(16)]
        a = dict(v=np.zeros(16), known=np.ones((16, 4), bool))
        a["m"] = d.mode(np.zeros((16, 4, 8, 2)), a["v"][:, None], np.tile([0,1,0,1], (16,1)))
        settings = [["base", 0], ["explicit_valid", .75], ["init_valid", 1],
                    ["explicit_valid", .5], ["explicit_valid", 1.]]
        with patch.multiple(d, rows=lambda e: rr, cache=lambda e: a, root=root,
                            out3=root/"P3/P3.1", split=lambda: dict(test=np.arange(16))):
            for case in ("controls", "redraw"):
                folder = root / ("P3/P3.1/study/test" if case == "controls" else "P2/P2.1/full")
                folder.mkdir(parents=True)
                (folder/"settings.json").write_text(json.dumps(settings))
                m = 13*4*4 if case == "controls" else 664
                for i in range(16):
                    feat = np.zeros((1, 4, 23))
                    feat[:, ::2, -1] = 1
                    np.savez(folder/f"{i}.npz", idx=[i], token=[str(i)], xy=np.zeros((1,m,8,2)),
                             lane=np.zeros((1,m), int), score=np.ones((1,m,7)), err=[0],
                             delta=[0], feat=feat, v=[0.])
                if case == "controls":
                    expected = {k: [384,0,384] for k in ["0.5","0.75","1.0"]}
                    out = p.controls(d, "test", dict(n=768, **expected))
                    self.assertEqual(out["known_grid"], {"base_success":384,"no_raw":384})
                else:
                    expected = {k: dict(counts=[512,1024,32,32,64]) for k in ["D0","N0","NS"]}
                    out = p.redraw(d, f, "full", expected)
                    self.assertEqual(out["NS"], [.5,.5,.5,0])


if __name__ == "__main__":
    unittest.main()
