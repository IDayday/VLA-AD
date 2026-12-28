"""Run python -m unittest test_physical36 in the training environment."""
from contextlib import contextmanager
import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from physical36 import r28_tail, sensitivity, proxy


def identity(e4, e5):
    return e4 + e5


@unittest.skipIf(torch is None, "requires PyTorch")
class PhysicalTests(unittest.TestCase):
    def setUp(self):
        self.z = torch.zeros((1, 8, 3), dtype=torch.float64)

    def test_clock_coordinates_and_lever(self):
        # At yaw0=pi/2 world +y is local +x. A 2 m world +x lever
        # contributes +2 m/rad toward world +y.
        template = self.z.expand(4, 8, 3)
        p = sensitivity(identity, template, [0., .25, 1.25, 4.], [0., 1.],
                        math.pi / 2, lever_world=[2., 0.])
        expected = torch.zeros_like(template)
        weights = template.new_tensor([1., 0., 2.])
        expected[1, 0] = .5 * weights
        expected[2, 1:3] = .5 * weights
        expected[3, -1] = weights
        torch.testing.assert_close(p.direction * p.gain[:, None, None], expected)
        self.assertEqual(p.valid.tolist(), [False, True, True, True])
        self.assertFalse(p.nominal.requires_grad)

    def test_earlier_scalar_projection_and_saturation(self):
        def integrated(e4, e5):
            return e4.cumsum(1) + e5
        p = sensitivity(integrated, self.z, 1., [1., 0.], 0., pre_s=.5)
        expected = self.z.clone()
        expected[0, 1, 0] = 1.
        torch.testing.assert_close(p.direction, expected)
        full = sensitivity(integrated, self.z, 1., [1., 0.], 0.)
        self.assertAlmostEqual(full.gain.item(), math.sqrt(2))
        sat = sensitivity(lambda a, b: (a + 2).clamp(-1., 1.), self.z, 4., [1., 0.], 0.)
        self.assertFalse(sat.valid.item())
        torch.testing.assert_close(sat.direction, self.z)

    def test_signed_slope_and_margins_under_no_grad(self):
        # d is +x at zero but the conditional response reverses at w_y=2.
        weight = torch.nn.Parameter(self.z.new_tensor(1.))

        def nonlinear(a, b):
            x, y, angle = a.unbind(-1)
            return torch.stack((weight * x * (1-y) + y*y, y, angle), -1) + b

        w, pilot, e5 = (self.z.clone() for _ in range(3))
        w[0, 0, 1], pilot[0, 0, 0], e5[0, 0, 0] = 2., 3.5, .25
        with torch.no_grad():
            p = sensitivity(nonlinear, self.z, .5, [1., 0.], 0.)
            m, s = proxy(nonlinear, p, w, pilot, -.1, e5=e5)
            self.assertAlmostEqual(m.item(), .65)
            self.assertAlmostEqual(s.item(), -1.)
            m0, _ = proxy(nonlinear, p, w, pilot, -.1)
            self.assertAlmostEqual(m0.item(), .4)
            delta = 1e-5 * p.direction
            fd = (nonlinear(w + delta, e5) - nonlinear(w - delta, e5)) / 2e-5
            torch.testing.assert_close(fd[:, 0, 0], s)
            self.assertFalse(torch.is_grad_enabled())
        self.assertIsNone(weight.grad)
        self.assertFalse(m.requires_grad or s.requires_grad)
        self.assertEqual(p.direction[0, 0, 0].item(), 1.)
        with self.assertRaises(ValueError):
            proxy(nonlinear, p, w + p.direction, pilot, -.1)

    def test_short_yaw_arc(self):
        e5 = self.z.clone()
        e5[0, :2, 2] = self.z.new_tensor([math.pi - .1, -math.pi + .1])
        pilot = self.z.clone()
        pilot[0, :2, 2] = -math.pi + .01
        p = sensitivity(identity, self.z, .75, [0., 1.], 0., lever_world=[2., 0.])
        m, _ = proxy(identity, p, self.z, pilot, .1, e5=e5)
        self.assertAlmostEqual(m.item(), .08)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            sensitivity(identity, self.z, 4.1, [1., 0.], 0.)
        with self.assertRaises(ValueError):
            sensitivity(identity, self.z, 1., [0., 0.], 0.)
        with self.assertRaises(ValueError):
            sensitivity(identity, self.z, 1., [1., 0.], 0., pre_s=1.)
        with self.assertRaises(RuntimeError), torch.inference_mode():
            sensitivity(identity, self.z, 1., [1., 0.], 0.)

    def test_against_r28_sample_with_synthetic_actor(self):
        # Import the real R28 law and sampler, faking only the hardware-bound actor.
        root = Path(__file__).resolve().parent.parent
        mod = importlib.util.find_spec("chain28")
        for directory in (root, root / "upstream"):
            path = directory / "noisemap28-research" / "chain28.py"
            if mod is None and path.is_file():
                mod = importlib.util.spec_from_file_location("chain28", path)
        if mod is None:
            self.skipTest("requires adjacent R28 research tree or chain28 on PYTHONPATH")
        chain28 = importlib.util.module_from_spec(mod)
        mod.loader.exec_module(chain28)
        h = SimpleNamespace(training=False, ddim_t=torch.tensor([9, 6, 4, 2, 0]),
                            final_action_clip_value=1., min_sampling_denoising_std=.04,
                            weight=torch.nn.Parameter(torch.tensor(.5)),
                            denorm_odo=lambda v: v * v.new_tensor([2., 3., 4.]))
        x = {"last_hidden_state": torch.tensor([0., 1.])}
        z = torch.arange(8).repeat(2, 2)
        tapes = .5 * torch.randn(2, 16, 6, 8, 3, generator=torch.Generator().manual_seed(36))
        tapes[0, 0, 5, 0, 0] = 30.  # force final clipping, keep the latent
        bound, steps = [], []

        @contextmanager
        def bind(requests):
            bound.append(requests)
            try:
                yield
            finally:
                bound.pop()

        def apply(head, c, v, t, k):
            self.assertTrue(torch.equal(t, head.ddim_t[k]))
            steps.append(int(k[0]))
            mu = head.weight * v + .01 * (c + bound[-1])[:, None, None]
            scale = .1 + .02 * v.square() if int(k[0]) == 4 else torch.zeros_like(v)
            return mu, scale

        sharing = SimpleNamespace(bind=bind, apply=apply,
                                  context=lambda h, x: x["last_hidden_state"],
                                  expanded=torch.repeat_interleave)
        with patch.dict(sys.modules, {"sharing": sharing, "chain28": chain28}):
            chain, plans = chain28.sample(h, x, z, tapes)
            steps.clear()
            tail = r28_tail(h, x, z, tapes[:, :, :4])
            self.assertEqual(steps, [0, 1, 2, 3])
            actual, decoded = tail.rollout(*tapes[:, :, 4:].reshape(-1, 2, 8, 3).unbind(1))
            self.assertEqual(steps, [0, 1, 2, 3, 4])
            torch.testing.assert_close(actual, chain.flatten(0, 1))
            torch.testing.assert_close(decoded, plans.flatten(0, 1))
            self.assertGreater(actual[0, -1, 0, 0].item(), 1.)
            self.assertEqual(decoded[0, 0, 0].item(), 2.)
            self.assertFalse(decoded.requires_grad or actual.requires_grad)
            # R36 rolls out four roots per scene. The derivative should include
            # the fourth sigma floor, fifth state derivative and denormalization.
            small = r28_tail(h, x, z[:, :4], tapes[:, :4, :4])
            p = sensitivity(small, small.template, .5, [1., 0.], 0.)
            torch.testing.assert_close(p.gain, torch.full((8,), .04 * .5 * 2))
            self.assertIsNone(h.weight.grad)
            h.training = True
            with self.assertRaises(ValueError):
                r28_tail(h, x, z, tapes[:, :, :4])


if __name__ == "__main__":
    unittest.main()
