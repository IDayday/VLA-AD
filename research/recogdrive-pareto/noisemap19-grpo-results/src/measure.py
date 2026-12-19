from engine19 import *

assert (W / "sreplay.json").exists() and (W / "dreplay.json").exists()
m = create()
dst = W / "paired"
dst.mkdir(exist_ok=True)
signs = None
for i in range(rank, 32, world):
    rr, dd = blocks()[i]
    ba = data(m, rr)
    bd = data(m, dd)
    for j in range(4):
        stream = f"pair-{i}-{j}"
        raw = tape(rr, stream + "A")
        for n in np.random.default_rng(key(stream)).permutation(
            ["A", "C", "D", "init", "four", "all", "null"]
        ):
            path = dst / f"{i:02}{j}{n}.npz"
            if path.exists():
                continue
            ids = {"init": [0], "four": [4], "all": range(6)}.get(n, [])
            t = (
                tape(dd if n == "D" else rr, stream + n)
                if n in ("D", "C", "null")
                else [(-v if l in ids else v) for l, v in enumerate(raw)]
            )
            torch.cuda.synchronize()
            start = time.perf_counter()
            z = episode(m, bd if n == "D" else ba, t)
            g = gradients(m, z)["total"]
            torch.cuda.synchronize()
            duration = time.perf_counter() - start
            if signs is None:
                signs = projection(g)
            a = {k: npy(signs[k] @ v) for k, v in g.items()}
            a.update({"norm_" + k: float(v.norm()) for k, v in g.items()})
            a.update(
                head=npy(g["out"]),
                seconds=duration,
                memory=torch.cuda.max_memory_allocated(),
            )
            for k, v in z.items():
                if k not in ("tracked", "source_lp"):
                    a["v_" + k] = npy(v)
            save(path, a)
        print(rank, i, j, flush=True)
