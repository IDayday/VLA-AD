"""Export anonymized aggregates only. Run after epoch 1 replay and the two IL probes."""
import os, json, hashlib
from pathlib import Path
import numpy as np
from compare import compare

p = Path(os.environ["P1"])
d = Path(os.environ["EXPORT"])
d.mkdir(exist_ok=True, parents=True)


def read(path):
    return json.loads(path.read_text())


def save(name, data, pretty=False):
    kw = dict(indent=2) if pretty else dict(separators=(",", ":"))
    (d / (name + ".json")).write_text(json.dumps(data, allow_nan=False, **kw) + "\n")


def sha(f):
    h = hashlib.sha256()
    with f.open("rb") as g:
        for q in iter(lambda: g.read(2**20), b""):
            h.update(q)
    return h.hexdigest()


def history(folder):
    return [json.loads(s) for s in (folder / "progress.jsonl").read_text().splitlines()]


m = read(p / "design/exposure.json")
save("exposure", m)
old = read(p / "legacy.json")
for views in old["arms"].values():
    for report in views.values():
        if isinstance(report, dict):
            report.pop("directed", None)
save("legacy", old)
save(
    "bank",
    {
        k: read(p / (k + ".json"))
        for k in ["train256", "train2048", "official256", "official2048"]
    },
    True,
)
pilot = {k: read(p / (k + ".json")) for k in ["quick", "memory1", "memory5"]}
for k in ["ddp-test", "il-B", "il-D0"]:
    folder = p / k
    pilot[k] = dict(
        config=read(folder / "config.json"),
        history=history(folder),
        end=int((folder / "complete").read_text()),
    )
save("probes", pilot, True)
gaps = [read(p / "gap1" / f"{j}.json") for j in range(13)]
gap = []
for row in zip(*gaps):
    assert len(set(i["t"] for i in row)) == 1
    out = {"t": row[0]["t"]}
    for k in "GHJ":
        x = [a[k] for a in row]
        out[k] = dict(
            mean=float(np.mean(x)),
            log_se=float(np.std(x, ddof=1) / np.sqrt(len(x))),
            mc_se=float(np.linalg.norm([a["mc_se"][k] for a in row]) / len(x)),
        )
    gap.append(out)
save("gap", gap, True)
scores = sorted(sum([read(p / "il-test" / f"scores-{i}.json") for i in range(16)], []))
assert [i for i, _ in scores] == list(range(12146))
nav = {k: float(np.mean([r[k] for _, r in scores])) for k in scores[0][1]}
nav.update(
    frames=len(scores),
    F=float(
        np.mean(
            [
                all(r[k] >= 0.999999 for k in r if k not in ("score", "ego_progress"))
                for _, r in scores
            ]
        )
    ),
    weights=sha(Path(os.environ["IL_CKPT"])),
)
paths = {k: p / "mini-control" / k for k in ["IL", "B128", "D128"]}
paths.update({k: p / "epoch1" / k for k in ["B", "D0"]})
paths.update({k: p / "curves" / "1" / (k + "-19") for k in ["A", "C", "D10", "neg"]})
table = {}
for name, folder in paths.items():
    report = read(folder / "report.json")
    save("replay-" + name, report)
    a = report["2-0"]
    table[name] = dict(
        solo=a["solo"],
        pair=a["control"]["paired"],
        K64=a["coverage"]["0-64"],
        cycle64=a["coverage"].get("1-64"),
    )
for i, layer in enumerate(["natural", "turn"]):
    save("bootstrap-" + layer, compare(paths, i))
history1 = {}
for name in ["A-19", "B-19", "C-19", "D0-19", "D10-19", "neg-19", "B-37", "D0-37"]:
    folder = p / "formal" / name
    h = history(folder)
    h = [i for i in h if i["epoch"] == 1 and (name.endswith("19") or i["step"] <= 200)]
    history1[name] = dict(config=read(folder / "config.json"), history=h)
    if name.endswith("19"):
        assert h[-1]["phase"] == "epoch" and h[-1]["step"] == 665
        history1[name]["weights"] = sha(folder / "epoch1.ckpt")
save("train", history1, True)
save(
    "summary",
    dict(
        target_epochs=200,
        epoch=1,
        seed=19,
        status="in progress",
        IL_navtest=nav,
        eval_natural=table,
    ),
    True,
)
