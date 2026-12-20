"""Opt-in fixed-request ReCogDrive GRPO. No edits to active Stage 2 or native losses."""
import contextlib
import contextvars
import os
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml
from hydra.utils import instantiate
from omegaconf import OmegaConf
from transformers.feature_extraction_utils import BatchFeature

from intent_model import attach, request, route
from navsim.agents.recogdrive.recogdrive_diffusion_planner import (
    ReCogDriveDiffusionPlanner as Base,
)

ROOT = Path(os.environ["G"])
KEY = "requested_intent"
ENTRY = contextvars.ContextVar("agent_entry_z", default=None)


def resolved(ckpt, behavior=False):
    """Parse primitive defaults from the checked-in launcher. Never run it or source user overrides."""
    cfg = OmegaConf.load(
        ROOT / "navsim/planning/script/config/common/agent/recogdrive_agent.yaml"
    )
    launch = (
        ROOT / "scripts/training/run_recogdrive_stage3_rl_2b_local.sh"
    ).read_text()
    defaults = dict(re.findall(r'^(\w+)="\$\{\w+:-([^$}\n]*)\}"', launch, re.M))
    applied = {}
    for key, var in re.findall(r'"agent\.(\w+)=\$\{(\w+)\}"', launch):
        if not key.startswith(("grpo_", "bc_", "reference_kl_")) and key != "lr":
            continue
        if var not in defaults or key not in cfg:
            continue
        value = defaults[var]
        if isinstance(cfg[key], float) or key == "lr":
            val = float(value)
        elif isinstance(cfg[key], bool):
            val = yaml.safe_load(value)
            assert isinstance(val, bool)
        elif isinstance(cfg[key], int):
            val = int(value)
        else:
            val = value
        cfg[key] = applied[key] = val
    for key, val in dict(
        grpo_sample_time=16,
        reference_kl_coeff=0.02,
        grpo_min_sampling_denoising_std=0.04,
        grpo_eval_min_sampling_denoising_std=0.0001,
        grpo_min_logprob_denoising_std=0.1,
        grpo_randn_clip_value=5.0,
        grpo_eval_randn_clip_value=1.0,
        grpo_use_gspo_ratio=False,
        bc_coeff_start=0.1,
        bc_coeff_end=0.05,
        bc_anneal_epochs=5,
        bc_anneal=True,
        grpo_reward_mode="safe_diffgrpo",
        grpo_advantage_mode="safe_zscore",
    ).items():
        assert applied.get(key) == val, (key, applied.get(key), val)
    if behavior:
        cfg.grpo_use_gspo_ratio = applied["grpo_use_gspo_ratio"] = True
    cfg.grpo = True
    cfg.stage3_objective = "grpo"
    cfg.checkpoint_path = ""
    cfg.reference_policy_checkpoint = str(ckpt)
    cfg.metric_cache_path = str(Path(os.environ["METRIC_ROOT"]) / "metric_cache_train")
    assert cfg.cache_hidden_state and not cfg.offline_rl_enabled
    return cfg, applied


def mark(ai, z):
    if ai is None:
        ai = BatchFeature(data={})
    if z is None or z.ndim != 1 or z.dtype != torch.long:
        raise ValueError("a one-dimensional int64 request is required")
    return BatchFeature(data={**ai, KEY: z})


def checked(ai, b):
    z = None if ai is None else ai.get(KEY)
    if z is None or z.shape != (b,) or z.dtype != torch.long:
        raise ValueError("missing or misaligned request")
    return z


class FixedRequestHead(Base):
    """Pass requests on each action batch to support grouped and arbitrary KL slices."""

    def _repeat_expert_action_input(self, action_input, repeat):
        z = checked(action_input, len(action_input.his_traj))
        return mark(
            super()._repeat_expert_action_input(action_input, repeat),
            z.repeat_interleave(repeat),
        )

    def forward_grpo(self, vl_features, action_input, *args, **kwargs):
        if KEY not in action_input:
            action_input = mark(action_input, ENTRY.get())
        checked(action_input, len(vl_features))
        return super().forward_grpo(vl_features, action_input, *args, **kwargs)

    def sample_chain(
        self,
        vl_features,
        his_traj_features,
        ego_status_features,
        init_actions=None,
        deterministic=False,
        action_input=None,
        allow_target_tokens=None,
    ):
        z = checked(action_input, len(vl_features))
        with request(z):
            return super().sample_chain(
                vl_features,
                his_traj_features,
                ego_status_features,
                init_actions,
                deterministic,
                action_input,
                allow_target_tokens,
            )

    def _chain_transition_distribution(
        self,
        vl_features,
        his_traj_features,
        ego_status_features,
        chains,
        deterministic=False,
        action_input=None,
    ):
        z = checked(action_input, len(chains))
        if chains.shape[1] != 6 or len(vl_features) != len(chains):
            raise ValueError("expected one five-step DDIM chain per request")
        with request(z.repeat_interleave(chains.shape[1] - 1)):
            return super()._chain_transition_distribution(
                vl_features,
                his_traj_features,
                ego_status_features,
                chains,
                deterministic,
                action_input,
            )

    def get_action(
        self, vl_features, action_input, init_actions=None, deterministic=False
    ):
        if KEY not in action_input:
            action_input = mark(action_input, ENTRY.get())
        with request(checked(action_input, len(vl_features))):
            return super().get_action(
                vl_features, action_input, init_actions, deterministic
            )

    def train(self, mode=True):
        super().train(mode)
        for key in ("old_policy", "behavior_policy", "route"):
            if hasattr(self, key):
                getattr(self, key).eval()
        return self


@contextlib.contextmanager
def planned(z):
    key = ENTRY.set(z)
    try:
        yield
    finally:
        ENTRY.reset(key)


@torch.no_grad()
def choose(a, x):
    if not hasattr(a.action_head, "route"):
        return None
    return route(a, x).argmax(1)


def fixed_agent_forward(a, x, y, tokens, z):
    """ReCogDriveAgent constructs its own action inputs. Bind once on entry."""
    with planned(z):
        return a(x, y, tokens)


def build(ckpt, arm, paths=None, behavior=False):
    cfg, applied = resolved(ckpt, behavior)
    # The constructor would otherwise initialize Stage 3 before the conditional weights exist.
    pending = []
    with patch.object(Base, "_init_grpo", lambda h, c: pending.append((h, c))):
        a = instantiate(cfg)
    h = a.action_head
    assert len(pending) == 1 and pending[0][0] is h and type(h) is Base
    assert a.stage3_objective == "grpo" and not h.offline_rl_cfg.enabled
    assert h.config.sampling_method == "ddim" and h.ddim_t.tolist() == [
        80,
        60,
        40,
        20,
        0,
    ]
    a.cpu()
    if arm in ("D0", "D10", "neg"):
        attach(a)
        h.__class__ = FixedRequestHead
        h.route.requires_grad_(False).eval()
    elif arm not in ("A", "B"):
        raise ValueError(arm)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    a.load_state_dict(
        {k.removeprefix("agent."): v for k, v in state.items()}, strict=True
    )
    expected = {
        k.removeprefix("agent.action_head."): v
        for k, v in state.items()
        if k.startswith("agent.action_head.")
    }
    assert expected.keys() == h.state_dict().keys()
    if paths is not None:
        h.metric_cache_loader = SimpleNamespace(metric_cache_paths=paths)
    h._init_grpo(pending[0][1])
    assert hasattr(h, "behavior_policy") == behavior
    for p in [h, h.old_policy] + ([h.behavior_policy] if behavior else []):
        have = p.state_dict()
        assert all(torch.equal(have[k], v) for k, v in expected.items())
        if p is not h:
            assert not any(t.requires_grad for t in p.parameters()) and not p.training
    for n, p in a.named_parameters():
        if not n.startswith("action_head."):
            p.requires_grad_(False)
    return a, applied
