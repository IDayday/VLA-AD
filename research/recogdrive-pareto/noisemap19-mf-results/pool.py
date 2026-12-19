"""Split pinned MF exports across independent devices, verify merges, then replay."""
import argparse, os, sys, time, json, pathlib, subprocess, hashlib
import numpy as np
from concurrent.futures import ThreadPoolExecutor

p = argparse.ArgumentParser()
p.add_argument("phase", choices=["export", "score"])
p.add_argument("fold", choices=["cal", "train", "eval"])
args = p.parse_args()
fold = args.fold
D = pathlib.Path(os.environ["WORK"])
V = pathlib.Path(os.environ["V"])
MF = pathlib.Path(os.environ["MF"])
sys.path.insert(0, str(V))
import p2_bank as bank

keys = [91] if fold == "train" else [239, 91, 137]
parts = [D / (fold + "-parts") / str(i) for i in range(16)]
rows = bank.scenes(fold, None)
by = {r["token"]: r for r in rows}
ids = [(d / (fold + ".txt")).read_text().splitlines() for d in parts]
assert sorted(by) == sorted(sum(ids, []))
assert list(by) == (D / (fold + ".txt")).read_text().splitlines()


def run(i):
    d = parts[i]
    a = time.monotonic()
    if args.phase == "export":
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=str(i),
            NAVSIM_DEVKIT_ROOT=str(MF),
            OPENSCENE_DATA_ROOT=str(d / "data"),
            PYTHONPATH=str(MF) + ":" + os.environ["PYTHONPATH"],
        )
        for key in keys:
            dest = d / f"mf-{key}"
            if not (dest / "manifest.json").exists():
                if dest.exists():
                    dest.rename(d / f"partial-{key}-{time.time_ns()}")
                with (d / f"log-{key}").open("ab") as log:
                    subprocess.run(
                        [
                            sys.executable,
                            "-Bu",
                            str(V / "mf_export.py"),
                            "--repo",
                            str(MF),
                            "--tokens",
                            str(d / (fold + ".txt")),
                            "--out",
                            str(dest),
                            "--seed",
                            str(key),
                            "--repeats",
                            "16",
                        ],
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
            m = json.loads((dest / "manifest.json").read_text())
            assert (
                m["scenes"] == len(ids[i])
                and m["repeats"] == 16
                and m["revision"] == bank.REV
                and m["seed"] == key
                and m["checkpoint_sha256"] == bank.SHA
            )
            for t in ids[i]:
                bank.read_export(dest, t, key)
    else:
        import contextlib

        with (d / "score.log").open("a") as log, contextlib.redirect_stdout(
            log
        ), contextlib.redirect_stderr(log):
            for key in keys:
                out = d / f"bank-{key}.npz"
                if out.exists():
                    continue
                scored = bank.score([by[t] for t in ids[i]], d / f"mf-{key}")
                assert int(scored["seed"]) == key
                tmp = out.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, **scored)
                tmp.replace(out)
    print(fold, args.phase, i, len(ids[i]), round(time.monotonic() - a, 2), flush=True)
    return i


start = time.monotonic()
if args.phase == "export":
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(run, range(16)))
else:
    from multiprocessing import get_context

    with get_context("fork").Pool(16) as pool:
        pool.map(run, range(16))
    for key in keys:
        data = []
        for d, seq in zip(parts, ids):
            with np.load(d / f"bank-{key}.npz", allow_pickle=False) as x:
                assert (
                    x["token"].tolist() == seq
                    and x["seed"] == key
                    and x["source"] == "ManeuverFlow"
                )
                data.append(dict(x))
        ix = {tok: i for i, tok in enumerate(sum(ids, []))}
        order = [ix[t] for t in by]
        allrows = {
            k: (v if v.ndim == 0 else np.concatenate([a[k] for a in data])[order])
            for k, v in data[0].items()
        }
        assert allrows["token"].tolist() == list(by)
        for k in ("PDMS", "F", "NC", "label"):
            assert (
                allrows[k].shape == (len(rows), 8, 16) and np.isfinite(allrows[k]).all()
            )
        out = D / f"{fold}-{key}.npz"
        if out.exists():
            with np.load(out) as z:
                for k, v in allrows.items():
                    np.testing.assert_array_equal(z[k], v)
        else:
            with out.open("xb") as f:
                np.savez_compressed(f, **allrows)
        print(
            "merged", fold, key, allrows["PDMS"].size, int((allrows["PDMS"] == 0).sum())
        )
print("total", fold, args.phase, round(time.monotonic() - start, 3))
