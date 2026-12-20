"""Check that replay produces the original supervised loss and its gradient."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from curve import read
from pilot_data import order, TOKENS
from rehearse import Rehearsal
from sharing import optimize
from intent_model import create
from intent_grpo import build
from samplers import source
from preflight import fingerprint


class Mini:
    def __init__(self):
        self.order = order()
        self.seen = np.ones(len(self.order), bool)

    def read(self, k, n):
        assert n == 1
        i = self.order[k]
        return read(i, str(TOKENS[i]))


def collect(a):
    return {
        k: p.grad.detach().cpu().clone()
        for k, p in a.named_parameters()
        if p.grad is not None
    }


def run(dest):
    torch.manual_seed(179395)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    reader = Mini()
    ck, sha = source("D0", 50)
    s = create("D0", "stage2")
    s.load_state_dict(
        {
            k.removeprefix("agent."): v
            for k, v in torch.load(ck, map_location="cpu", weights_only=False)[
                "state_dict"
            ].items()
        },
        strict=True,
    )
    s.cuda().train()
    a, _ = build(ck, "D0", {})
    a.cuda().train()
    h = a.action_head
    h.old_policy.eval()
    h.set_frozen_modules_to_eval_mode()
    fingerprint0 = fingerprint(a)
    out = {"source": sha}
    for name in ("replay", "extra"):
        aux = Rehearsal(reader, name)
        s.zero_grad(set_to_none=True)
        a.zero_grad(set_to_none=True)
        v = aux.loss(s.action_head, 4)
        v.backward()
        ref = collect(s)
        with optimize(h, True):
            w = aux.loss(h, 4)
            w.backward()
        got = collect(a)
        assert got.keys() == ref.keys()
        assert "action_head.model.timestep_encoder.intent.weight" in got
        assert all("route" not in k and "old_policy" not in k for k in got)
        err = (
            sum((g - ref[k]).double().square().sum() for k, g in got.items())
            / sum(vv.double().square().sum() for vv in ref.values())
        ) ** 0.5
        assert err < 0.001 and abs(float(v - w)) < 1.0e-5, (err, float(v), float(w))
        with optimize(h, True):
            add = aux.backward(
                h, [p for p in a.parameters() if p.requires_grad], 4, 0.1
            )
        assert abs(add["cosine"] - 1) < 1.0e-5
        assert fingerprint(a) == fingerprint0
        out[name] = dict(
            meta=aux.meta,
            loss=float(w),
            native_loss=float(v),
            relative_grad=float(err),
            clone=add,
        )
    assert out["replay"]["meta"]["paired_rows"] == out["extra"]["meta"]["paired_rows"]
    print(
        "ok",
        [(k, out[k]["loss"], out[k]["relative_grad"]) for k in ("replay", "extra")],
    )
    dest.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    run(p.parse_args().dest)
