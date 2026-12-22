"""CPU checks without private inputs."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

import reliable28 as r


def labels(n=4):
    y = np.ones((n,3,8,9),dtype="f")
    y[...,8] = np.arange(8)
    return y


class Camera:
    identity = "synthetic"

    def __getitem__(self, row):
        return np.zeros((6,6,10,1024),dtype="float16"),None


class Data:
    def __init__(self):
        self.ids = np.arange(4)
        self.w = np.ones(4,dtype="f")
        self.y = labels()
        self.y[:,:,0,[0,1,7]]=0
        self.y[:,1,1,8]=0

    def __len__(self):
        return len(self.ids)

    def frames(self,row):
        return torch.ones(5,1536,dtype=torch.bfloat16),torch.zeros(24)


class Checks(unittest.TestCase):
    def test_repeat(self):
        from teacher27 import choices
        y = labels()
        y[0,:,:,8] = (np.arange(8)+1)%8
        y[0,:2,3,8] = 3
        y[0,:,3,0] = [.90,.90,.82]
        y[1,:,:,0] = .89
        y[1,:,4,0] = .895
        y[2,:,:,7] = 0
        y[2,:,6,0] = 0
        y[3,:,0,7] = 0
        target = r.repeat_target(torch.from_numpy(y))
        self.assertEqual(target.tolist(),[3,4,0,1])
        np.testing.assert_array_equal(target.numpy(),choices(y)["repeat"][0])

    def test_partition(self):
        y = torch.tensor(Data().y)
        self.assertEqual(r.events(y)[0,:,1].tolist(),[0,1,0])
        x = torch.zeros((4,8,6),requires_grad=True)
        obj = r.objective(x,y,"partition")
        self.assertTrue(torch.allclose(obj,torch.full_like(obj,np.log(6))))
        obj.mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.all(x.grad[:,0,3:5]==0))
        self.assertTrue(torch.all(x.grad[:,0,5]>0))
        t = torch.tensor([[[0.,0.,0.,20.,0.,0.]]])
        self.assertAlmostEqual(r.expected_score(t).item(),2/3,places=6)

    def test_fit(self):
        cfg = dict(seed=19,lr=.0002,steps=2,interval=1,batch=2)
        device = torch.device("cpu")
        data = Data()
        cam = Camera()
        ds = r.p.Observations(data.frames,data.ids,cam)
        routes = dict(value=np.ones(4,dtype=int),Dense4096=np.zeros(4,dtype=int))
        with tempfile.TemporaryDirectory() as temp:
            for arm in r.ARMS:
                dest = Path(temp)/arm
                r.train(arm,data,data,cam,cfg,device,0,dest)
                h = r.p.fit26.read(dest/"fit.json")
                self.assertEqual(h["sha"],r.p.fit26.bank.file_digest(dest/"best.pt"))
                ck = torch.load(dest/"best.pt",map_location="cpu",weights_only=True)
                self.assertEqual(ck["step"],max(h["history"],key=lambda item:item["S"])["step"])
                model = r.Policy(arm)
                model.load_state_dict(ck["net"])
                routes[arm] = r.p.predict(model,ds,device,0)
        report = r.report(data.y,np.array([0,0,0,1]),routes)
        self.assertEqual(len(report["paired"]),4)
        for v in report["levels"].values():
            self.assertAlmostEqual(v["W_loss"][0]+v["F_other_loss"][0]+v["fail_loss"][0]+v["S"][0],100)
            self.assertAlmostEqual(v["WS"][0]+v["F_other_score"][0]+v["fail_score"][0],v["S"][0])

    def test_shared_parameters(self):
        torch.manual_seed(19)
        old = r.p.Request(width=16).state_dict()
        for arm in r.ARMS:
            torch.manual_seed(19)
            new = r.Policy(arm,width=16).state_dict()
            for k in old:
                if arm=="partition" and k.startswith("readout.3."):
                    continue
                self.assertTrue(torch.equal(old[k],new[k]),k)


if __name__ == "__main__":
    unittest.main()
