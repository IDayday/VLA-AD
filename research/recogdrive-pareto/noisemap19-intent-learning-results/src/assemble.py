"""Check every independent arm and form the private report.py inputs. Only aggregate files go to release."""
import json, hashlib, sys, os, shutil
from pathlib import Path
import numpy as np
import maneuvers as mf
import report

work = Path(os.environ["WORK"])
release = work / "release"


def read(p):
    return json.loads(p.read_bytes())


def write(p, d):
    p.parent.mkdir(exist_ok=True, parents=True)
    s = (
        json.dumps(
            d,
            ensure_ascii=False,
            indent=1,
            allow_nan=False,
            default=lambda x: x.tolist(),
        )
        + "\n"
    )
    if p.exists():
        assert p.read_text() == s, p
    else:
        p.write_text(s)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def eq(src, dst):
    if dst.exists():
        assert sha(src) == sha(dst)
    else:
        shutil.copyfile(src, dst)


def deck(mode, seed, key):
    if mode == "smoke":
        return work / "mf8-smoke"
    name = (
        "mf8-pilot"
        if mode == "pilot"
        else "mf8-repeat-" + str(seed) + ("" if key == 91 else "-key" + str(key))
    )
    return work / name


def assemble(mode, seed, key):
    dest = deck(mode, seed, key)
    if mode != "smoke":
        dest.mkdir(exist_ok=True)
        expected = None
        for a in mf.ARMS:
            p = work / "shards" / f"{mode}-{seed}.{key}" / a
            cfg = read(p / "options.json")
            assert cfg["arms"] == a and (cfg["mode"], cfg["seed"], cfg["eval_key"]) == (
                mode,
                seed,
                key,
            )
            cfg.update(arms=",".join(mf.ARMS))
            if expected is not None:
                assert expected == cfg
            expected = cfg
            for f in [
                "checks.json",
                "counts.json",
                "route.pt",
                "eval.npz",
                "prior.npz",
            ]:
                eq(p / f, dest / f)
            assert (p / a / "summary.json").is_file()
            if not (dest / a).exists():
                (dest / a).symlink_to(p / a, target_is_directory=True)
        write(dest / "options.json", expected)
    opts = read(dest / "options.json")
    checks = read(dest / "checks.json")
    assert (
        checks["draws"] == 6
        and checks["replay_max_error"] < 1e-5
        and checks["source_repeat_max_error"] < 1e-5
        and checks["grad_norm"] > 0
    )
    info = read(dest / "counts.json")
    n = info["evaluation"]["frames"]
    target = release / dest.name
    for f in ["options.json", "counts.json", "checks.json"]:
        write(target / f, read(dest / f))
    weights = {f: sha(dest / f) for f in ["route.pt", "prior.npz"]}
    if mode == "pilot":
        assert info == read(work / "mf8-counts.json")
    header = opts["arms"].split(",")
    for arm in header:
        folder = dest / arm
        q = read(folder / "summary.json")
        assert q["updates"] == (0 if arm == "c2" else (8 if mode == "smoke" else 1440))
        t = np.load(folder / "trace.npy")
        assert t.shape == (n, 57, 6) and np.isfinite(t).all()
        assert np.all(t[:, 1:9, 0] == np.arange(8))
        assert np.all(t[:, 9:25, 0] == np.repeat(np.arange(8), 2))
        assert np.all(t[:, 41:, 0] == t[:, :1, 0])
        if arm == "c2":
            assert np.all(t[:, 1:9, 1:4] == t[:, 1:2, 1:4])
        write(target / arm / "summary.json", q)
        if arm != "c2":
            eq(folder / "learning.jsonl", target / arm / "learning.jsonl")
            for p in sorted(folder.glob("adapter-*.pt")):
                weights[arm + "/" + p.name] = sha(p)
        print(
            dest.name,
            arm,
            " ".join(
                f'{k}={d["mean"]:.5f}'
                for k, d in q["metrics"]["natural"].items()
                if k in ("hit", "pair", "single_F", "single_PDMS", "uniform_classes")
                and d["mean"] is not None
            ),
        )
    write(target / "weights.json", weights)
    return dest


if __name__ == "__main__":
    mode = sys.argv[1]
    spec = {
        "smoke": [(19, 43)],
        "pilot": [(19, 43)],
        "repeat": [(i, 91) for i in (19, 37, 71)],
        "stability": [(19, 137)],
    }
    write(release / "mf8-counts.json", read(work / "mf8-counts.json"))
    paths = [
        assemble("repeat" if mode == "stability" else mode, s, k) for s, k in spec[mode]
    ]
    if mode != "smoke":
        write(release / f"mf8-{mode}-paired.json", report.summary(paths))
    if mode == "stability":
        ref = deck("repeat", 19, 91)
        assert read(release / ref.name / "weights.json") == read(
            release / paths[0].name / "weights.json"
        )
        for arm in mf.ARMS[1:]:
            assert sha(ref / arm / "learning.jsonl") == sha(
                paths[0] / arm / "learning.jsonl"
            )
        assert sha(ref / "eval.npz") == sha(paths[0] / "eval.npz")
