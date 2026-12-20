"""Collect released summaries without shipping state, weights, or episode records."""

from pathlib import Path
import argparse
import json
import shutil
import numpy as np
from held_contrasts import bootstrap, MODELS, SEEDS, ARMS, READOUTS, curves


def write(file, res):
    file.write_text(json.dumps(res, allow_nan=False, indent=2) + "\n")


def read(file):
    return json.loads(file.read_bytes())


def collect(root, target, group):
    src = root / ("50b" if group == 2 else ("50r" if group else "50"))
    folder = target / ("bounded" if group == 2 else ("relative" if group else "fixed"))
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for s in SEEDS:
        for m in MODELS:
            d = src / m / str(s)
            q = read(d / "verified-1600.json")
            cfg = read(d / "config.json")
            assert q["steps"] == 1600 and q["draws"] == 1600 * 4 * 16 * 16
            assert cfg["baseline"] == ("group" if group else 0.7)
            assert cfg["name"] == q["arm"] == m and cfg["seed"] == q["seed"] == s
            assert cfg["generator"] == q["generator"] and cfg["code"] == q["code"]
            assert cfg["arms"] == list(ARMS) and cfg["schedule"] == q["order"]
            assert cfg["observations"] == q["observations"]
            records.append(dict(config=cfg, audit=q))
    assert len(set(z["config"]["ids"] for z in records)) == 1
    assert len(set(z["audit"]["observations"] for z in records)) == 1
    for seed in SEEDS:
        assert (
            len({v["audit"]["order"] for v in records if v["audit"]["seed"] == seed})
            == 1
        )
    summaries = {}
    for m in MODELS:
        each = [v["audit"]["statistics"] for v in records if v["audit"]["arm"] == m]
        summaries[m] = {
            k: np.mean([j[k] for j in each], axis=0).tolist() for k in each[0]
        }
        print(
            m,
            [
                (k, np.round(summaries[m][k], 3).tolist())
                for k in ["covered", "F", "group_constant", "KL"]
            ],
        )
    write(
        folder / "updates.json",
        dict(
            records=records,
            mean=summaries,
            draws=sum(z["audit"]["draws"] for z in records),
        ),
    )
    files = {
        "speed": "speed",
        "learn-1600-1-91": "dev",
        "learn-1600-2-91": "held",
        "learn-1600-2-239": "new_pool",
        "temperature-1600": "temperature",
        "direct-1600": "direct",
    }
    if not group:
        files["decomposition-1600"] = "decomposition"
    for a, b in files.items():
        source = src / (a + ".json")
        shutil.copyfile(source, folder / (b + ".json"))
    return folder


def cross(root, bank, dst):
    result = {}
    for ks in ([91, 137], [239]):
        a, steps, n = curves(root / "50", bank, 1600, 2, ks, True)
        b, steps2, n2 = curves(root / "50r", bank, 1600, 2, ks, True)
        assert n == n2 == 13 and steps == steps2
        np.testing.assert_array_equal(a[0], b[0])
        ci = bootstrap(n)
        out = {}
        for label, c in [
            ("last", b[-1] - a[-1]),
            ("area", np.trapz(b - a, x=steps, axis=0) / steps[-1]),
        ]:
            dif = {}
            for j, name in enumerate(READOUTS):
                trials = {}
                for k, arm in enumerate(ARMS):
                    update = c[:, j, k] - c[:, j, 0]
                    trials[arm] = dict(
                        D0=ci(c[0, j, k]),
                        neg=ci(c[1, j, k]),
                        D0_change=ci(update[0]),
                        neg_change=ci(update[1]),
                        triple=ci(update[0] - update[1]),
                    )
                dif[name] = trials
            out[label] = dif
        result[str(ks[0])] = out
    for metric in ["sample", "top1"]:
        for arm in ["mixture", "balanced"]:
            d = result["91"]["last"][metric][arm]
            print(metric, arm, {k: np.round(v["R"], 3).tolist() for k, v in d.items()})
    write(dst / "objectives.json", result)


def main(opt):
    dest = opt.target
    code = dest / "code"
    code.mkdir(exist_ok=True, parents=True)
    for path in Path(__file__).resolve().parent.iterdir():
        if path.is_file() and path.suffix in (".py", ".md"):
            shutil.copyfile(path, code / path.name)
    shutil.copyfile(opt.root / "50sa/smoke_source.py", code / "smoke_source.py")
    write(
        dest / "startup.json",
        dict(
            config=read(opt.root / "50sa/D0/19/config.json"),
            run=read(opt.root / "50sa/D0/19/step-0003.json"),
        ),
    )
    collect(opt.root, dest, False)
    if opt.all or opt.extension:
        collect(opt.root, dest, True)
        cross(opt.root, opt.bank, dest)
    if opt.extension:
        collect(opt.root, dest, 2)
        ex = dest / "extension"
        ex.mkdir(exist_ok=True)
        for model in MODELS:
            shutil.copyfile(
                opt.root / "extra50" / "extra" / model / "confirmed.json",
                ex / f"inputs-{model}.json",
            )
        for step in [0, 1600]:
            for key in [91, 239]:
                f = f"direction-{step}-2048-{key}.json"
                shutil.copyfile(opt.root / "50r" / f, ex / f)
        for m, n in [
            ("fixed", "fixed"),
            ("relative", "relative"),
            ("bounded", "bounded"),
            ("relative-vs-fixed", "relative-vs-fixed"),
            ("bounded-vs-relative", "bounded-vs-relative"),
        ]:
            shutil.copyfile(
                opt.root / "extension-results" / f"{m}-confirm.json", ex / f"{n}.json"
            )
        shutil.copyfile(
            opt.root / "extension-results/bounded-vs-relative-original.json",
            dest / "bounded" / "vs-relative.json",
        )
        shutil.copyfile(
            opt.root / "paired-1600.json", dest / "bounded" / "training_pairs.json"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ["root", "bank", "target"]:
        p.add_argument(arg, type=Path)
    p.add_argument("--all", action="store_true")
    p.add_argument("--extension", action="store_true")
    main(p.parse_args())
