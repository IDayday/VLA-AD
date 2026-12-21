"""CPU contract tests. No NAVSIM, D0 weights, simulator or GPU required."""
from contextlib import contextmanager
from contextvars import ContextVar
import sys
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from execution27 import Adapter, adapted, denoise_loss, features


ACTIVE = ContextVar("test_request", default=None)


@contextmanager
def request(z):
    key = ACTIVE.set((z, None))
    try:
        yield
    finally:
        ACTIVE.reset(key)


class FrozenStub(nn.Module):
    """Emulate the D0 intent hook and the scalar target-conditioned loss API."""
    def __init__(self):
        super().__init__()
        self.action_head = nn.Module()
        self.action_head.model = nn.Module()
        enc = nn.Identity()
        self.action_head.model.timestep_encoder = enc
        enc.intent = nn.Embedding(9, 384, padding_idx=8)

        def original(module, args, out):
            setting = ACTIVE.get()
            return out if setting is None else out + module.intent(setting[0])

        enc.register_forward_hook(original)
        self.readout = nn.Linear(384, 24)

    def forward(self, x, targets):
        self.received = (x, targets)
        cond = self.action_head.model.timestep_encoder(x["last_hidden_state"][:, 0, :384])
        pred = self.readout(cond).reshape(-1, 8, 3)
        loss = (pred - targets["trajectory"]).square().mean()
        return {"diffusion_loss": loss, "loss": loss + 100}


class TestExecution(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1729)
        self.fake = SimpleNamespace(ACTIVE=ACTIVE, request=request)
        if "intent_model" in sys.modules:
            self.addCleanup(sys.modules.__setitem__, "intent_model", sys.modules["intent_model"])
        else:
            self.addCleanup(sys.modules.pop, "intent_model")
        sys.modules["intent_model"] = self.fake
        self.agent = FrozenStub()
        self.adapter = Adapter()
        self.enc = self.agent.action_head.model.timestep_encoder
        self.tokens = torch.randn(2, 5, 1536, dtype=torch.bfloat16, requires_grad=True)
        self.state = torch.randn(2, 24, requires_grad=True)
        self.z = torch.tensor([1, 7])
        self.inputs = self.tokens, self.state, self.z
        self.base = torch.randn(2, 384)

    def test_gradients_and_original_inputs(self):
        teacher = torch.randn(2, 8, 3, requires_grad=True)
        initial = [p.detach().clone() for p in self.agent.parameters()]
        opt = torch.optim.AdamW(self.adapter.parameters(), lr=0.003)
        for i in range(2):
            opt.zero_grad(set_to_none=True)
            loss = denoise_loss(self.agent, self.adapter, *self.inputs, teacher)
            self.assertFalse(self.agent.training)
            self.assertEqual(len(self.enc._forward_hooks), 1)
            self.assertLess(loss.item(), 100)
            loss.backward()
            self.assertGreater(self.adapter.out.weight.grad.norm().item(), 0)
            if i:
                for layer in (self.adapter.scene[1], self.adapter.ego[0], self.adapter.intent):
                    self.assertGreater(layer.weight.grad.norm().item(), 0)
            opt.step()
        x, targets = self.agent.received
        self.assertTrue(torch.equal(x["history_trajectory"].flatten(1), self.state[:, :12]))
        self.assertTrue(torch.equal(x["status_feature"], self.state[:, 12:20]))
        self.assertTrue(torch.equal(x["high_command_one_hot"], self.state[:, 20:]))
        self.assertTrue(torch.equal(x["valid_len"], torch.tensor([5, 5])))
        self.assertTrue(torch.equal(targets["trajectory"], teacher))
        for p, old in zip(self.agent.parameters(), initial):
            self.assertFalse(p.requires_grad)
            self.assertIsNone(p.grad)
            self.assertTrue(torch.equal(p, old))
        for item in (self.tokens, self.state, teacher):
            self.assertIsNone(item.grad)

    @torch.inference_mode()
    def test_off_identity_bounded_on_and_nested_sampler(self):
        with request(self.z):
            old = self.enc(self.base)
        with adapted(self.agent, self.adapter, *self.inputs):
            self.assertTrue(torch.equal(self.enc(self.base), old))
        self.adapter.out.bias.fill_(100)
        residual = self.adapter(*self.inputs, quality=torch.tensor([0., 1.]))
        self.assertTrue((residual.abs() <= 0.02).all())
        with adapted(self.agent, self.adapter, *self.inputs):
            with request(self.z.clone()):
                for _ in range(5):
                    self.assertTrue(torch.equal(self.enc(self.base), old + residual))
        self.assertIsNone(ACTIVE.get())
        self.assertEqual(len(self.enc._forward_hooks), 1)
        with request(self.z):
            self.assertTrue(torch.equal(self.enc(self.base), old))
        self.assertTrue(torch.equal(self.enc(self.base), self.base))

    def test_cleanup_restores_outer_request_after_error(self):
        outer = self.z.flip(0)
        with request(outer):
            old = self.enc(self.base)
            with self.assertRaisesRegex(ValueError, "sampler request"):
                with adapted(self.agent, self.adapter, *self.inputs), request(outer):
                    self.enc(self.base)
            self.assertIs(ACTIVE.get()[0], outer)
            self.assertTrue(torch.equal(self.enc(self.base), old))
        with self.assertRaisesRegex(RuntimeError, "nested"):
            with adapted(self.agent, self.adapter, *self.inputs):
                with adapted(self.agent, self.adapter, *self.inputs):
                    self.fail("nested adapter should be rejected")
        self.assertEqual(len(self.enc._forward_hooks), 1)
        self.assertIsNone(ACTIVE.get())

    def test_train_pair(self):
        import numpy as np
        import fit_execution27 as ex
        data = SimpleNamespace(ids=np.arange(2),p=np.ones((2,3,8,8,3),dtype="f"),
            frames=lambda i:(self.tokens[i].detach(),self.state[i].detach()))
        data.p[:,1] = .25
        rows = dict(i=np.array([0,1]),z=np.array([2,3]),good=np.array([0,0]),control=np.array([1,1]))
        changed = []
        for arm in ("good","control"):
            ds = ex.Targets(data,rows,arm)
            model,curve = ex.fit(self.agent,ds,torch.device("cpu"),2,2,0)
            self.assertGreater(curve[-1]["residual_rms"],0)
            changed.append(model.out.weight.detach())
        self.assertFalse(torch.equal(*changed))
        self.assertEqual(len(self.enc._forward_hooks),1)

    def test_malformed_input(self):
        with self.assertRaises(ValueError):
            self.adapter(self.tokens, self.state, torch.tensor([0, 8]))
        with self.assertRaises(ValueError):
            self.adapter(*self.inputs, quality=torch.tensor([0., float("nan")]))
        with self.assertRaises(ValueError):
            features(self.tokens, self.state[:, :-1])
        with self.assertRaises(ValueError):
            denoise_loss(self.agent, self.adapter, *self.inputs, torch.zeros(2, 8, 2))


if __name__ == "__main__":
    unittest.main()
