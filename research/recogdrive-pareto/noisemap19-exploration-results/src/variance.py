from engine19 import *
from protocol import read
from collections import defaultdict

m = create()
ps = parts(m)["out"]
rr = read("train")
folder = W / "bc"
folder.mkdir(exist_ok=True)
for i in range(rank, 32, world):
    pair = rr[4 * i : 4 * i + 2]
    b = data(m, pair)
    dest = folder / f"{i:02}.npz"
    if dest.exists():
        continue
    t = tape(pair, "auxiliary")
    record = []
    for j in range(4):
        if j:
            t[12:] = tape(pair, "bc-alt" + str(j))[12:]
        z = episode(m, b, t)
        if not j:
            fixed = {
                k: npy(z[k])
                for k in [
                    "plan",
                    "adv",
                    "scores",
                    "raw",
                    "policy_loss",
                    "reference_kl_loss",
                ]
            }
        for k, a in fixed.items():
            np.testing.assert_array_equal(a, npy(z[k]))

        def g(x, retain):
            return npy(flatten(torch.autograd.grad(x, ps, retain_graph=retain), ps))

        record.append([g(0.05 * z["bc_loss"], True), g(z["loss"], False)])
        del z
    q = np.asarray(record)
    assert np.max(abs((q[:, 1] - q[:, 0]) - (q[:1, 1] - q[:1, 0]))) < 2e-6
    save(dest, dict(g=q))
if rank == 0:
    path = Path(os.environ["BANK_ROOT"]) / "outputs/goal93/C2/resume.pt"
    a = c.retry(lambda: torch.load(path, weights_only=True, map_location="cpu"))
    assert a["arm"] == "C2" and len(a["actor"]) == 347
    params = [(k, v) for k, v in m.named_parameters() if v.requires_grad]
    ids = a["optimizer"]["param_groups"][0]["params"]
    assert len(ids) == len(params)
    names = []
    for (k, v), i in zip(params, ids):
        s = a["optimizer"]["state"][i]
        assert int(s["step"]) == a["step"] and s["exp_avg"].shape == v.shape
        if any(v is x for x in ps):
            names.append(k)
    put(
        W / "restore.json",
        dict(
            step=a["step"],
            lr=a["optimizer"]["param_groups"][0]["lr"],
            sha256=sha(path),
            moment_tensors=len(ids),
            output=names,
        ),
    )
