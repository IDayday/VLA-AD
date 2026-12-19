"""Check every trainable parameter and original failure, without updating."""
from engine19 import *

m = create()
rr = blocks()[0][0]
b = data(m, rr)
params = [p for p in m.parameters() if p.requires_grad]


def case(t):
    m.zero_grad(set_to_none=True)
    z = episode(m, b, t)
    z["loss"].backward()
    assert not any(p.grad is not None for p in m.old_policy.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    return flatten([p.grad for p in params], params), {
        k: flatten([p.grad for p in ps], ps) for k, ps in parts(m).items()
    }


comp = []
for name, path in [
    ("initial", W / "try/s-base.npz"),
    ("d", W / "d-base.npz"),
    ("s", W / "s-base.npz"),
    ("keyed", None),
]:
    if name == "d" or (path and not path.exists()):
        continue
    if path:
        a = dict(np.load(path))
        t = [*a["raw"].swapaxes(0, 1), *a["bc_raw"].swapaxes(0, 1)]
    else:
        t = tape(rr, "keyed-cert")
    x, w = case(t)
    y, _ = case(t)
    e = float((x - y).abs().max())
    d = max(float(abs(npy(w[k]) - a[k]).max()) for k in w) if path else 0
    print(name, len(x), e, d, flush=True)
    assert max(e, d) < 2e-6
    comp.append(
        dict(
            case=name,
            parameters=len(x),
            norm=float(x.norm()),
            full_repeat_max=e,
            subset_max=d if path else None,
        )
    )
put(W / "fullcheck.json", comp)
