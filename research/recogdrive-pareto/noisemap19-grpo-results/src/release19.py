"""Export only aggregates into RUN_ROOT/exports. Timing receipts are optional."""
from blocks19 import *
from probe import draw_tilt
import platform

out = W / "exports"
info = get(W / "manifest.json")
v = dict(np.load(W / "heads.npz"))
assert get(W / "lock.json")["selected"] == "all"
calls = []
for p in sorted(W.glob("invoke-*.json")):
    a = get(p)
    task = p.name.split("-")[2].removesuffix("_run")
    assert a["ExecutionState"] == "completed"
    calls.append(
        dict(
            task=task,
            exit_code=int(a["RemoteExitCode"]),
            seconds=a["DurationMs"] / 1000,
            processes=16 if task in ("survey", "measure", "finite", "single") else 1,
        )
    )
if calls:
    csvwrite(out / "runtime.csv", calls)
sets = blocks()
rows = co["pilot"] + co["cal"] + co["eval"][:64]
assert len(set(group(z[0]) for x in sets for z in x)) == 64


def summary(r):
    return dict(n=len(r), groups=len(set(map(group, r))), digest=digest(r))


splits = {
    k: summary(w)
    for k, w in dict(
        survey=rows,
        train=[r for pair in sets for r in pair[0]],
        other=[r for pair in sets for r in pair[1]],
        step=samples["cal"][:64],
        grid=co["eval"],
        adapters=co["fit"],
    ).items()
}
records = []
for seed in range(8):
    i = seed + 16
    for axis, alpha in [
        ("positive", 0.25),
        ("negative", 0.25),
        ("random", 0.25),
        ("positive", 0.5),
        ("positive", 0.0),
    ]:
        chosen = []
        for rep in [1, 2]:
            sign = v["sign"][4 * i + rep]
            if axis == "negative":
                sign = -sign
            if axis == "random":
                sign *= np.random.default_rng(key(i, rep, "random")).choice([-1, 1])
            chosen.append(
                int(
                    draw_tilt(
                        [1],
                        [-1],
                        [sign],
                        alpha,
                        np.random.default_rng(key(i, rep, "tilt")),
                    )[0]
                )
            )
        records.append(dict(seed=seed, axis=axis, alpha=alpha, replicas=chosen))
csvwrite(out / "tilt_draws.csv", records)
keys = hashlib.sha256()
for i, rr in enumerate(sets):
    for j in range(4):
        for t in ["A", "C", "D", "null"]:
            for a in tape(rr[int(t == "D")], f"pair-{i}-{j}" + t):
                keys.update(a.tobytes())
put(
    out / "fingerprint.json",
    dict(
        head=info["head"],
        lane="ea6736ae41ec761b729d93887e09922253eebc7d",
        extension="4e964f2346748f2289ef8505e14b42f57a8a7889",
        splits=splits,
        master="gr19",
        input_key="SHA256(JSON(run, grouped log, token, stream, slot, step, role)) first 8 bytes little endian / NumPy default_rng float32",
        gaussian_sha256=keys.hexdigest(),
        projection=dict(
            seed=190732,
            dimensions=64,
            order=["out", "first", "last"],
            sign_magnitude=0.125,
        ),
        locked=get(W / "lock.json"),
        dropout="off",
        environment="deterministic fixed logged replay",
        teacher="separate IL reference and BC streams, shared with A for B",
        normalized="per 32 observations, population SD floored at 1e-6 then clip to [-5,5]",
        cost_model="36 scored plans and 670 denoiser evaluations per local loss, excluding backward",
        step="reset head only, AdamW, no scheduler or AMP, initial step 0, one clip at norm 1",
        gate="STOP S4 and A3",
    ),
)
