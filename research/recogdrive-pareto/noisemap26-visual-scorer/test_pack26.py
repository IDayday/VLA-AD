"""Tiny local fixtures. No private logs or transformer downloads."""
import io
from contextlib import redirect_stdout
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from PIL import Image

from pack26 import VisualCache, encode, history, main, manifest_rows


def frames():
    return [dict(log_name="A", token=f"t{i}", timestamp=i*500000,
                 ego2global_translation=[0.,i,0.], ego2global_rotation=[.5**.5,0,0,.5**.5],
                 cams={"CAM_"+k:dict(data_path=f"{i}-{k}.png") for k in ("F0","L0","R0")})
            for i in range(6)]


class PackTests(unittest.TestCase):
    def test_time_and_pose(self):
        data = frames()
        images,pose = history(data,3,True,1e6)
        self.assertEqual(images, ["0-F0.png","1-F0.png","2-F0.png","3-F0.png","3-L0.png","3-R0.png"])
        np.testing.assert_allclose(pose[:4,0],[-3,-2,-1,0])
        np.testing.assert_allclose(pose[:,1:3],0,atol=1e-6)
        np.testing.assert_allclose(pose[:,3],[-1.5,-1,-.5,0,0,0])
        with self.assertRaises(ValueError):
            history(data,2,False,1e6)
        data[0]["timestamp"]=4000000
        with self.assertRaises(ValueError):
            history(data,3,False,1e6)

    def test_patch_tokens(self):
        class TinyVision:
            config = SimpleNamespace(patch_size=14)
            def __call__(self,pixel_values,return_dict):
                row = torch.arange(1+18*30,dtype=torch.float32)[None,:,None]
                return SimpleNamespace(last_hidden_state=row)
        model = TinyVision()
        frame = torch.zeros((1,3,252,420))
        xx = encode(model,frame,"internvl")
        self.assertEqual(xx.shape,(1,6,10,1))
        self.assertEqual(xx[0,0,0,0],32.)
        model.config.num_register_tokens = 3
        with self.assertRaises(ValueError):
            encode(model,frame,"dinov2")

    def test_pipeline(self):
        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            d = Path(temp)
            table = d/"manifest.npz"
            np.savez(table,row=[9,4],token=["t4","t3"])
            o = d/"out"
            args = ["--manifest",str(table),"--out",str(o)]
            images = ["--images",temp]
            data = frames()
            (d/"log.pkl").write_bytes(pickle.dumps(data))
            for i in range(5):
                for k in ("F0","L0","R0"):
                    Image.new("RGB",(32,24),(40*i,1,2)).save(d/f"{i}-{k}.png")
            main([*args,*images,"--scan","--logs",temp,"--sides"])
            # Missing t5 image must not be touched. t3 and t4 share three historical F0 images.
            with np.load(o/"index.npz",allow_pickle=False) as ix:
                self.assertEqual(len(ix["paths"]),9)
            model = d/"jit.pt"
            torch.jit.script(torch.nn.AvgPool2d(14)).save(str(model))
            for rank in (0,1):
                main([*args,*images,"--backend","jit","--model",str(model),"--world","2",
                      "--rank",str(rank),"--batch","3"])
                if rank==0:
                    with self.assertRaises(ValueError):
                        main([*args,"--verify"])
            main([*args,"--verify"])
            cache = VisualCache(o,table)
            a,p = cache[4]
            self.assertEqual((cache.channels,cache.views), (3,6))
            self.assertEqual(a.shape,(6,6,10,3))
            self.assertEqual(p.shape,(6,4))
            self.assertTrue(np.all(np.diff(a[:4,0,0,0])>0))
            np.testing.assert_array_equal(a[1:4],pickle.loads(pickle.dumps(cache))[9][0][:3])
            with self.assertRaises(KeyError):
                cache[5]
            with (o/"grid-0.npy").open("ab") as f:
                f.write(b"corrupt")
            with self.assertRaises(ValueError):
                main([*args,"--verify"])
            np.savez(table,row=[4,9],token=["t4","t3"])
            with self.assertRaises(AssertionError):
                VisualCache(o,table)
            np.savez(table,row=[4,9],token=["t3","t3"])
            with self.assertRaises(ValueError):
                manifest_rows(table)


if __name__=="__main__":
    unittest.main()
