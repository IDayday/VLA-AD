"""Native IL parity, condition, and two-request memorization checks on actual data."""
import os, sys, json, torch, time, numpy as np
from pathlib import Path
from intent_model import create, attach, request, route, collate
from navsim.planning.script.run_training_recogdrive import custom_collate_fn
from transformers.feature_extraction_utils import BatchFeature

r = Path(os.environ["P1"])
p = Path(os.environ["NAV8"])
torch.manual_seed(19)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
a = create("B", "il").cuda()
h = a.action_head
print("loaded", sum(w.numel() for w in a.parameters() if w.requires_grad), flush=True)
split = np.load(r / "design/split.npy")
plan = np.load(p / "plan.npy", mmap_mode="r")
offset = np.load(p / "offset.npy")
tokens = np.load(p / "tokens.npy")


def select():
    for f in sorted((r / "tracking").glob("*.npz")):
        j = int(f.stem) * 128
        if split[j] or f.name.endswith("tmp.npz"):
            continue
        y = np.load(f)["execution"]
        for i in range(j, j + 128):
            if split[i]:
                continue
            l, u = offset[i : i + 2]
            c = y[l - offset[j] : u - offset[j]]
            for z in ((2, 3), (1, 3), (0, 2)):
                if np.isin(z, c).all():
                    idx = [l + np.flatnonzero(c == k)[0] for k in z]
                    if abs(plan[idx[0], -1, 0] - plan[idx[1], -1, 0]) > 4:
                        return i, idx, z


i, idx, zs = select()
t = str(tokens[i])
f = torch.load(
    Path(os.environ["TRAIN_FEATURES"]) / t[:2] / (t + ".pt"),
    map_location="cpu",
    weights_only=True,
)
assert f["token"] == t
items = [(f["features"], dict(trajectory=torch.tensor(plan[k])), t) for k in idx]
x, y, t = collate(items)
x = {k: v.cuda() for k, v in x.items()}
y = {"trajectory": y["trajectory"].cuda()}
ai = BatchFeature(
    data=dict(
        his_traj=x["history_trajectory"].flatten(1),
        status_feature=x["status_feature"],
        history_trajectory=x["history_trajectory"],
        high_command_one_hot=x["high_command_one_hot"],
    )
)
z = torch.tensor(zs, device="cuda")
a.train()


def backward():
    torch.manual_seed(191)
    a.zero_grad(set_to_none=True)
    pred = a(x, y, t)
    pred.loss.backward()
    return pred.loss.detach().item(), {
        k: v.grad.detach().clone()
        for k, v in a.named_parameters()
        if v.grad is not None
    }


base, grads = backward()
attach(a)
a.cuda()
with request(torch.full_like(z, 8)):
    same, other = backward()
assert base == same
d = max(float((v - other[k]).abs().max()) for k, v in grads.items())
assert d == 0
del grads, other
trace = []
with request(z, trace):
    loss, g = backward()
enc = h.model.timestep_encoder
assert enc.intent.weight.grad.norm() > 0
print(
    "native parity",
    d,
    "trace",
    trace[0][0].tolist(),
    zs,
    float(enc.intent.weight.grad.norm()),
    flush=True,
)
del g
a.eval()
with torch.no_grad():
    torch.manual_seed(611)
    orig = a(x)["pred_traj"]
    torch.manual_seed(611)
    with request(torch.full_like(z, 8)):
        off = a(x)["pred_traj"]
    torch.testing.assert_close(orig, off, atol=0, rtol=0)
    assert h.norm_odo(y["trajectory"]).shape == (2, 8, 3)
    sys.path.insert(0, os.environ["S"])
    from bank_scan import norm_odo, alpha_schedule

    np.testing.assert_allclose(
        norm_odo(plan[idx]), h.norm_odo(y["trajectory"]).cpu().numpy(), atol=2e-7
    )
    np.testing.assert_allclose(
        h.ddpm_alphas_cumprod.cpu().numpy(), alpha_schedule(), atol=1e-7
    )
print("inference parity ok", flush=True)
a.train()
opt = torch.optim.AdamW(
    [v for v in a.parameters() if v.requires_grad],
    lr=5e-5,
    betas=(0.9, 0.95),
    weight_decay=1e-4,
)
results = {}
limit = int(os.getenv("N", 400))
factor = int(os.getenv("COPIES", 1))
with torch.no_grad():
    enc.intent.weight.mul_(float(os.getenv("GAIN", 1)))
xx = {k: v.repeat((factor,) + (1,) * (v.ndim - 1)) for k, v in x.items()}
yy = {"trajectory": y["trajectory"].repeat(factor, 1, 1)}
for step in range(limit + 1):
    if step in [
        0,
        20,
        50,
        100,
        200,
        400,
        600,
        800,
        1000,
        1200,
        1600,
        2000,
        2400,
        limit,
    ]:
        a.eval()
        trace = []
        with torch.no_grad():
            pred = []
            for k in zs:
                torch.manual_seed(91)
                with request(torch.full_like(z, k), trace):
                    pred.append(a(x)["pred_traj"][0])
            pred = torch.stack(pred)
            assert len(trace) == 10
            results[step] = pred.cpu().numpy()
            print(
                "step",
                step,
                "end x",
                pred[:, -1, 0].tolist(),
                "mean error",
                (pred - y["trajectory"]).norm(dim=-1).mean().item(),
                flush=True,
            )
        a.train()
    if step == limit:
        break
    opt.zero_grad(set_to_none=True)
    with request(z.repeat(factor)):
        loss = a(xx, yy, t * factor).loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(a.parameters(), 1.0)
    opt.step()
np.savez(
    r / os.getenv("OUT", "quick.npz"),
    i=i,
    z=zs,
    steps=list(results),
    p=np.stack(list(results.values())),
    target=plan[idx],
    grad_diff=d,
)
