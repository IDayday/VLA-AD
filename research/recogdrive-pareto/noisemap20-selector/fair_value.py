"""Create isolated 200-epoch value-head ablations from fc35ede. Python stdlib only.

Run fair_value.py DEST with a fresh private destination. Keep NEW pointing to the
old private teacher run and reuse PYTHONPATH from noisemap20-value-results/reproduce.sh.
Run DEST/learn_fair.py MODE SEED for V1-all and V3-coherent, seeds 19, 37, 71.
Run DEST/lock_fair.py once. Predictions and locked decisions stay under DEST.
"""
import argparse
import hashlib
from pathlib import Path


SOURCE = Path(__file__).resolve().parent.parent / "noisemap20-value-results/code"
PINS = {
    "learn.py": "2f45be2cab4ad3e2d0e8fdea792e5a512e285e623993f010dc3e1fe3affafcb7",
    "lock.py": "ed291f51c22d7757c37f20484b5a729c6888278b7a213a74c45aabca01d52fdc",
}


def source(name):
    data = (SOURCE / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != PINS[name]:
        raise ValueError(f"Expected unmodified fc35ede {name} with LF endings")
    return data.decode("utf-8")


def edit(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Missing or ambiguous anchor: {old!r}")
    return text.replace(old, new, 1)


def learn():
    s = source("learn.py")
    s = edit(s, '    torch.set_num_threads(1)', '''    if mode not in ("V1-all", "V3-coherent") or fold != "main" or seed not in original.SEEDS:
        raise ValueError("Expected V1-all or V3-coherent and an original main-fold seed")
    variant = mode
    mode = {"V1-all": "V1", "V3-coherent": "V3"}[variant]
    torch.set_num_threads(1)''')
    s = edit(s, '    mu = x[train].mean(0)', '''    # Absolute scores require the reference label too. Reference deltas are zero by definition.
    width = 8 if mode == "V1" else 7
    if width == 8:
        mask.fill_(1)
    assert (mask.sum(1) == width).all()
    mu = x[train].mean(0)''')
    s = edit(s, ' / (len(ix) * 7)', ' / (len(ix) * width)')
    s = edit(s, 'nn.functional.softplus(a[:, :, 8:])',
             'a[:, :, 5:6].sigmoid() * a[:, :, 8:].sigmoid()')
    s = edit(s, '    prefix = ROOT / "switch" / f"{mode}-{seed}-{fold}"',
             '''        assert (pred[..., 8] <= pred[..., 5]).all()
    prefix = Path(__file__).resolve().parent / "switch" / f"{variant}-{seed}-{fold}"''')
    start = s.index('    torch.save(')
    end = s.index('    print(mode, seed, fold', start)
    s = edit(s, s[start:end], '''    with prefix.with_suffix(".pt").open("xb") as ck:
        torch.save(dict(mu=mu, sd=sd, model=weights, epoch=epoch, sha=h, variant=variant), ck)
    with prefix.with_suffix(".npz").open("xb") as scores:
        np.savez(
            scores, variant=variant, pred=pred, valid=ids[valid], held=held,
            sha=h, curve=history, epoch=epoch,
        )
''')
    s = edit(s, '    print(mode, seed, fold', '    print(variant, seed, fold')
    return s


def lock():
    s = source("lock.py")
    s = edit(s, 'src = ROOT / "full"', '''src = ROOT / "full"
private = Path(__file__).resolve().parent
out = private / "locked"''')
    s = edit(s, 'np.load(ROOT / "switch"', 'np.load(private / "switch"')
    s = edit(s, '        assert f["sha"] == h',
             '        assert f["sha"] == h and f["variant"].item() == mode')
    s = edit(s, 'for mode in ["V1", "V2", "V3", "shift"]:', '''# Also compare at the archived thresholds to separate fitting from grid choice.
doc["fixed"] = {"V1-all": [0.03, 0, 1, 1, 1], "V3-coherent": [0.01, 0, 1, 1, 1]}
for mode in doc["fixed"]:''')
    s = edit(s, '    choices = []', '''    z[mode + "_fixed"] = act(p, doc["fixed"][mode])
    choices = []''')
    for name in ("pen in [0, 1]", "lim in limits"):
        s = edit(s, f'for {name} if mode in ("V3", "shift")',
                 f'for {name} if mode == "V3-coherent"')
    # Retain the original holdout grid, fallback and switch-rate matching.
    start = s.index('    if mode == "V3":')
    end = s.index('    gap = margins[k]', start)
    s = edit(s, s[start:end], '''    if mode == "V3-coherent":
        u = act(p, [best["config"][0] if best else 0, 0, 1, 1, 1])
        z[mode + "_ungated"] = u
        doc["calibration"]["holdout"] = calibration(p[:n], y, b, u[:n])
target = int((z["V3-coherent"][:n] != b).sum())
for k in ("FullFP", "V1-all"):
''')
    s = edit(s, s[s.index('dump(ROOT / "lock.json"'):], '''out.mkdir(exist_ok=False)
dump(out / "lock.json", doc)
np.savez(out / "routes.npz", row=held, sha=h, **{k: q[n:] for k, q in z.items()})
print("locked", sha(out / "lock.json"), doc["holdout"])
''')
    return s


def create(dest):
    scripts = {"learn_fair.py": learn(), "lock_fair.py": lock()}
    for name, text in scripts.items():
        compile(text, name, "exec")
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, text in scripts.items():
        with (dest / name).open("xb") as f:
            f.write(text.encode("utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    create(parser.parse_args().dest)
