"""Paired R35 Gaussian tapes and trajectory generation. No policy updates.

Every request gets eight standard-normal tapes. Each 6 x 8 x 3 tape includes
one initial state and five innovations. Keep the initial state unmodified.
"""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

REQUESTS = (1, 3)
KEYS = tuple(range(350101, 350109))
LAWS = ("train", "deploy", "floor_only", "clip_only", "both")
SHAPE = (len(REQUESTS), len(KEYS))


def noise_tape(row):
    # Match eval32.solve exactly, including the float64 -> float32 conversion.
    eps = [np.random.default_rng(np.random.SeedSequence([k, int(row)]))
           .standard_normal((6, 1, 8, 3))[:, 0] for k in KEYS]
    return np.stack([eps] * len(REQUESTS)).astype(np.float32)


def factors(name, train_floor, deploy_floor, deploy_clip):
    """The floor and the innovation clip are independent switches."""
    if name not in LAWS:
        raise ValueError(name)
    floor = train_floor if name in ("train", "clip_only") else deploy_floor
    clip = None if name in ("train", "floor_only") else deploy_clip
    return float(floor), None if clip is None else float(clip)


def runtime(head):
    if head.config.sampling_method != "ddim" or int(head.ddim_steps) != 5:
        raise RuntimeError("requires the R32 five-step DDIM policy")
    final_clip = getattr(head, "final_action_clip_value", 1.)
    return dict(
        method="ddim", timesteps=[int(t) for t in head.ddim_t],
        eval_floor=float(getattr(head, "eval_min_sampling_denoising_std", .0001)),
        eval_clip=float(getattr(head, "eval_randn_clip_value", 1.)),
        final_clip=None if final_clip is None else float(final_clip),
        denoised_clip=float(getattr(head, "denoised_clip_value", 1.)),
    )


@contextmanager
def trace(head):
    """Record the unmodified native DDIM inputs and raw std for five steps."""
    records = []
    final = []
    moment, denorm = head.p_mean_variance, head.denorm_odo

    def traced(x, *args, **kwargs):
        incoming = x.detach().clone()
        result = moment(x, *args, **kwargs)
        std = (.5 * result[1]).exp().expand_as(incoming)
        records.append((incoming, std))
        return result

    def traced_denorm(x, *args, **kwargs):
        final.append(x.detach().clone())
        return denorm(x, *args, **kwargs)

    with patch.object(head, "p_mean_variance", traced), patch.object(head, "denorm_odo", traced_denorm):
        yield records, final


def collect(raw, outputs, eps, floor, bound, final_clip):
    """Flatten batched and scalar calls into the same [request,key,step] layout."""
    import torch
    records, final = outputs
    if len(records) not in (5, 80) or not final:
        raise RuntimeError("unexpected native rollout shape")
    # Training: five callbacks x 16 rows. Deployment: 16 calls x five callbacks.
    def stacked(items):
        return torch.stack(items, dim=1).reshape(2, 8, 5, 8, 3).float().cpu().numpy()

    inputs = stacked([i for i, _ in records])
    sigmas = stacked([s for _, s in records])
    end = torch.cat(final, dim=0).reshape(2, 8, 8, 3).float().cpu().numpy()
    if not np.array_equal(inputs[:, :, 0], eps[:, :, 0]):
        raise RuntimeError("initial noise or request order differs from the common tape")
    if not all(np.isfinite(x).all() for x in (inputs, sigmas, end, raw)):
        raise FloatingPointError("nonfinite sampler output")
    # final saturation includes equality. step_std is before clipping innovations.
    return dict(
        plans=np.asarray(raw).reshape(2, 8, 8, 3),
        step_inputs=inputs,
        raw_sigma=sigmas.mean((-1, -2)),
        step_std=np.maximum(sigmas, floor).mean((-1, -2)),
        noise_clip_frac=(np.abs(eps[:, :, 1:]) > (np.inf if bound is None else bound)).mean((-1, -2)),
        clip_frac=(np.abs(end) >= (np.inf if final_clip is None else final_clip)).mean((-1, -2)),
    )


def deploy(agent, x, row, settings):
    import eval32
    with trace(agent.action_head) as data:
        plans = np.stack([eval32.solve(agent, x, row, key, z)
                          for z in REQUESTS for key in KEYS])
    return collect(plans, data, noise_tape(row), settings["eval_floor"],
                   settings["eval_clip"], settings["final_clip"])


def train_laws(agent, x, row, deploy_settings):
    """Run R28 sample verbatim except the two explicitly named interventions."""
    import chain28
    import torch

    head = agent.action_head
    eps = noise_tape(row)
    device = x["last_hidden_state"].device
    z = torch.as_tensor(REQUESTS, device=device).repeat_interleave(8)[None]
    tape = torch.as_tensor(eps, device=device).reshape(1, 16, 6, 8, 3)
    out = {}
    for name in LAWS:
        if name == "deploy":
            continue
        floor, bound = factors(name, chain28.FLOOR,
                               deploy_settings["eval_floor"], deploy_settings["eval_clip"])
        e = tape.clone()
        if bound is not None:
            e[:, :, 1:].clamp_(-bound, bound)

        def replaced(h, context, v, t, k):
            # The same definition as chain28._law except the scalar clamp floor.
            # Keep chain28._check and its test of the *model's* configured floor.
            from sharing import apply
            mu, sigma = apply(h, context, v, t, k)
            return torch.distributions.Normal(mu.float(), sigma.float().clamp_min(floor),
                                              validate_args=False)

        with trace(head) as data:
            if name in ("floor_only", "both"):
                with patch.object(chain28, "_law", replaced):
                    _, plans = chain28.sample(head, x, z, e)
            else:
                _, plans = chain28.sample(head, x, z, e)
        out[name] = collect(plans.cpu().numpy(), data, eps, floor, bound,
                            float(head.final_action_clip_value))
    return out


def combine(laws):
    """Keep per-step means and paired input divergence, drop private latent tensors."""
    fields = {k: np.stack([laws[name][k] for name in LAWS])
              for k in laws["train"] if k != "step_inputs"}
    inputs = np.stack([laws[name]["step_inputs"] for name in LAWS])
    fields["step_in_mse"] = np.square(inputs - laws["deploy"]["step_inputs"]).mean((-1, -2))
    return fields
