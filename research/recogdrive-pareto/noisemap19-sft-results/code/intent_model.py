"""Opt-in Stage 2 head extension. The baseline has no new weights or hooks."""
import contextlib, contextvars, os
from pathlib import Path
import torch
import torch.nn as nn
from torch.nn import functional as F
from omegaconf import OmegaConf
from hydra.utils import instantiate
from navsim.planning.script.run_training_recogdrive import (
    custom_collate_fn,
    AgentLightningModule,
)
from navsim.agents.recogdrive.recogdrive_agent import ReCogDriveAgent

ACTIVE = contextvars.ContextVar("requested_execution", default=None)


@contextlib.contextmanager
def request(z, trace=None):
    key = ACTIVE.set((z, trace))
    try:
        yield
    finally:
        ACTIVE.reset(key)


def inject(module, args, output):
    setting = ACTIVE.get()
    if setting is None:
        return output
    z, trace = setting
    vec = module.intent(z)
    if trace is not None:
        trace.append(
            (args[0].detach().cpu(), z.detach().cpu(), float(vec.detach().norm()))
        )
    return output + vec.to(output.dtype)


def route(a, x):
    h = x["last_hidden_state"].detach()
    valid = x["valid_len"]
    mask = torch.arange(h.size(1), device=h.device)[None, :] < valid[:, None]
    pooled = (h * mask.unsqueeze(-1)).sum(1, dtype=torch.float32) / valid[
        :, None
    ].clamp_min(1)
    state = torch.cat(
        [
            x["history_trajectory"].flatten(1),
            x["status_feature"],
            x["high_command_one_hot"],
        ],
        dim=1,
    )
    return a.action_head.route(torch.cat([pooled, state.detach()], 1)).float()


def attach(a):
    h = a.action_head
    enc = h.model.timestep_encoder
    dim = enc.timestep_embedder.linear_2.out_features
    assert dim == 384
    with torch.random.fork_rng(devices=[]):
        enc.intent = nn.Embedding(9, dim, padding_idx=8)
        nn.init.normal_(enc.intent.weight, std=0.04)
        with torch.no_grad():
            enc.intent.weight[8].zero_()
        h.route = nn.Sequential(
            nn.LayerNorm(1560), nn.Linear(1560, 192), nn.SiLU(), nn.Linear(192, 8)
        )
    enc.register_forward_hook(inject)
    return a


def create(arm, init):
    cfg = OmegaConf.load(
        Path(os.environ["G"])
        / "navsim/planning/script/config/common/agent/recogdrive_agent.yaml"
    )
    assert (
        cfg.grpo is False
        and cfg.checkpoint_path == ""
        and cfg.cache_hidden_state
        and cfg.vlm_size == "small"
    )
    a = instantiate(cfg)
    assert isinstance(a, ReCogDriveAgent)
    a.initialize()
    h = a.action_head
    assert h.config.sampling_method == "ddim" and h.ddim_t.tolist() == [
        80,
        60,
        40,
        20,
        0,
    ]
    if init == "il":
        obj = torch.load(os.environ["IL_CKPT"], map_location="cpu", weights_only=False)
        state = {
            k.removeprefix("agent."): v for k, v in obj.get("state_dict", obj).items()
        }
        m, u = a.load_state_dict(state, strict=False)
        assert not u and len(m) == 208 and all(".cot_" in k for k in m), (
            len(m),
            u,
            [k for k in m if ".cot_" not in k][:5],
        )
    elif init != "stage2":
        raise ValueError(init)
    if arm not in ("A", "B"):
        attach(a)
    a._set_trainable_parameters()
    return a


def collate(items):
    x, y, t = custom_collate_fn(items)
    x["valid_len"] = torch.tensor([i[0]["last_hidden_state"].shape[0] for i in items])
    for k in ["z", "q", "row"]:
        if k in items[0][1]:
            y[k] = torch.stack([r[1][k] for r in items])
    return x, y, t


class IntentModule(AgentLightningModule):
    def _step(self, batch, logging_prefix):
        x, y, t = batch
        assert "support_trajectories" not in y
        if not hasattr(self.agent.action_head, "route"):
            return super()._step(batch, logging_prefix)
        logits = route(self.agent, x)
        z = y["z"] if self.training else logits.argmax(1)
        with request(z):
            loss = super()._step(batch, logging_prefix)
        if self.training:
            q = y["q"]
            ce = -(q * logits.log_softmax(1)).sum(-1).sum() / q.sum().clamp_min(1.0)
            self.log(
                "route_ce",
                ce,
                on_epoch=True,
                on_step=False,
                sync_dist=True,
                batch_size=len(t),
            )
            return loss + 0.01 * ce
        return loss
