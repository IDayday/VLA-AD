from pathlib import Path
import os, hashlib

WEIGHT = Path(os.environ.get("E170_CKPT", "/data/epoch_170-step_0068680.ckpt"))
DIGEST = "57ddbb6fd3280837eec4a64eea041512fddd33bffc30f4d84f6c932481d03a8a"


def verify():
    h = hashlib.sha256()
    with WEIGHT.open("rb") as f:
        for buf in iter(lambda: f.read(4194304), b""):
            h.update(buf)
    if h.hexdigest() != DIGEST:
        raise RuntimeError("Stage 2 E170 weight differs from archived result")


def make_e170(rows, dev="cpu"):
    import core, torch

    original = core.WEIGHT
    core.WEIGHT = WEIGHT
    try:
        m = core.make_model(rows, dev)
    finally:
        core.WEIGHT = original
    state = m.state_dict()
    ref = m.old_policy.state_dict()
    assert len(ref) == 347 and len(state) == 694
    assert all(torch.equal(state[k], v) for k, v in ref.items())
    assert all(not p.requires_grad for p in m.old_policy.parameters())
    assert str(m.config.grpo_cfg.reference_policy_checkpoint) == str(WEIGHT)
    return m
