from engine19 import *

m = create()
rr = blocks()[0][0]
b = data(m, rr)
put(W / "manifest.json", manifest(m))
print("ready", flush=True)
# Freeze the initial state for future runs. Original pilot inputs were recorded in full.
torch.manual_seed(190744)
for det in [True, False]:
    if (W / ("dreplay.json" if det else "sreplay.json")).exists():
        continue
    tag = "d" if det else "s"

    def run(t, deep=False):
        z = episode(m, b, t, det)
        g = gradients(m, z, deep)
        u = {k: npy(v) for k, v in z.items()}
        u.update({k: npy(v) for k, v in g["total"].items()})
        return u, g

    a, g = run(None, True)
    t = [*a["raw"].swapaxes(0, 1), *a["bc_raw"].swapaxes(0, 1)]
    save(W / (tag + "-base.npz"), a)
    print("original", tag, a["loss"], flush=True)

    def err(x, y):
        return {k: float(np.max(abs(x[k] - y[k]))) for k in x}

    u, _ = run(t)
    v, _ = run(t)
    floor = err(u, v)
    tol = {k: max(2e-6, 3 * f) for k, f in floor.items()}
    assert max(tol.values()) < 0.001
    put(W / (tag + "tol.json"), tol)
    r, _ = run(t)
    dif = err(a, r)
    assert all(dif[k] <= tol[k] for k in a), dif
    proj = projection(g["total"])
    stats = []
    for k, x in g["total"].items():
        vals = {n: w[k] for n, w in g.items()}
        for h in ["policy", "total"]:
            delta = vals[h] - sum(
                vals[n]
                for n in (
                    ["step" + str(j + 1) for j in range(5)]
                    if h == "policy"
                    else ["policy", "BC", "KL"]
                )
            )
            vals["res_" + h] = delta
            print(k, h, float(delta.norm()), float(vals[h].norm()), flush=True)
            assert (
                delta.abs().max() < 2e-6
                and delta.norm() < 0.001 * vals[h].norm() + 1e-7
            )
        for n, y in vals.items():
            stats.append(
                dict(
                    chain=tag,
                    block=k,
                    loss=n,
                    norm=float(y.norm()),
                    dot_total=float(y @ x),
                    dot_policy=float(y @ vals["policy"]),
                    projected_norm=float((proj[k] @ y).norm()),
                    projected_dot=float((proj[k] @ y) @ (proj[k] @ x)),
                )
            )
    changed = np.array(t[0]).copy()
    changed[0] = tape(rr, "swap")[0][0]
    e, _ = run([changed, *t[1:]])
    dep = []
    for k in ["mean", "plan", "scores", "advantages", "adv_before", "adv", "lp"]:
        for n, s in zip(
            ["slot", "same", "other"], [slice(1), slice(1, 16), slice(16, 32)]
        ):
            v = abs(e[k] - a[k])[s]
            dep.append(
                dict(
                    chain=tag,
                    name=k,
                    where=n,
                    maximum=v.max(),
                    changed=(v.reshape(len(v), -1).max(1) > tol[k]).sum(),
                )
            )
    put(
        W / (tag + "replay.json"),
        dict(
            floor=floor,
            tolerance=tol,
            max_error=dif,
            loss=float(a["loss"]),
            masks={k: float(v.mean()) for k, v in a.items() if k.endswith("mask")},
            stats=stats,
            dep=dep,
        ),
    )
    print("passed", tag, max(dif.values()), flush=True)
