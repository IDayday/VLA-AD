from engine19 import *

m = create()
b = data(m, blocks()[0][0])
result = []
for tag, folder in [("initial", W / "try"), ("repeat", W)]:
    if not (folder / "s-base.npz").exists():
        continue
    a = dict(np.load(folder / "s-base.npz"))
    t = [*a["raw"].swapaxes(0, 1), *a["bc_raw"].swapaxes(0, 1)]
    z = episode(m, b, t)
    g = gradients(m, z, True)
    for k, x in g["policy"].items():
        sums = sum(g["step" + str(i + 1)][k] for i in range(5))
        ref = float(x.norm())
        err = float((x - sums).norm())
        row = dict(
            case=tag,
            block=k,
            relative=err / ref,
            norm=ref,
            residual=err,
            full_repeat_max=float(abs(npy(g["total"][k]) - a[k]).max()),
        )
        print(row, flush=True)
        result.append(row)
assert all(
    r["full_repeat_max"] <= 2e-6 and r["relative"] < 0.001 and r["residual"] < 2e-6
    for r in result
)
put(W / "residual.json", result)
