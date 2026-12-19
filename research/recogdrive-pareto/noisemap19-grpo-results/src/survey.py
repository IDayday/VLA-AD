from engine19 import *
from device import gen

assert (W / "sreplay.json").exists()
dst = W / "survey"
dst.mkdir(exist_ok=True)
rows = co["pilot"] + co["cal"] + co["eval"][:64]
for tag in ["C2", "IL"]:
    m = create(tag == "C2")
    for i in range(rank, 64, world):
        path = dst / f"{tag}{i:02}.npz"
        if path.exists():
            continue
        rr = rows[2 * i : 2 * i + 2]
        b = data(m, rr)
        with torch.no_grad():
            results = []
            for j in range(8):
                z = episode(m, b, tape(rr, f"S1-training-{j}"))
                results.append(
                    {
                        n: npy(z[n])
                        for n in [
                            "scores",
                            "plan",
                            "adv",
                            "adv_before",
                            "group_weight",
                            "rewards",
                            "advantages",
                        ]
                    }
                )
            a = {n: np.stack([z[n] for z in results]) for n in results[0]}
            t = torch.tensor(
                np.stack(tape(rr, "S1-deploy", False, 64), 1), device=dev
            ).reshape(2, 64, 6, 8, 3)
            with k.simple(m), k.share(m):
                ctx = k.context(m, b[0], b[1])
                a["deploy"] = npy(gen(m, ctx, t[:, :, 0], t[:, :, 1:]))
            save(path, a)
    del m
