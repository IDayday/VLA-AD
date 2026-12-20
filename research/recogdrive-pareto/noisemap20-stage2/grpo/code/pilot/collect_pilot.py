"""Release aggregate tables and code. Private trajectories and optimizer states stay local."""

from pathlib import Path
import argparse
import shutil
import json


def run(base, dst, arms, complete):
    src = Path(__file__).resolve().parent.parent
    work = base / "pilot"

    def record(path, name):
        dest = dst / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        if path.suffix == ".json":
            r = json.loads(path.read_bytes())
            raw = json.dumps(r, ensure_ascii=False, indent=2, allow_nan=False)
            if len(raw.encode()) > 305000:
                raw = json.dumps(
                    r, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                )
            if len(raw.encode()) > 305000:
                assert isinstance(r, list) and len(r) == 2
                for j, val in enumerate(r):
                    out = json.dumps(val, separators=(",", ":"), allow_nan=False)
                    assert len(out) < 305000
                    dest.with_name(dest.stem + f"-{j}.json").write_text(out + "\n")
                if dest.exists():
                    dest.unlink()
                return
            dest.write_text(raw + "\n")
        else:
            shutil.copyfile(path, dest)

    for item in [src, src / "pilot"]:
        for path in sorted(item.iterdir()):
            if path.is_file() and path.suffix in (".py", ".md"):
                record(path, Path("code") / path.relative_to(src))
    for stem in ["A", "B", "D0", "D0-behavior", "VR"]:
        file = stem + ".json"
        record(base / "preflight" / "50" / file, "preflight/" + file)
    for file in ["effects.json", "inputs.json"]:
        record(base / "samplers" / "50" / file, "samplers/" + file)
    for file in [
        "par1.json",
        "baseline.json",
        "parB.json",
        "rehearsal.json",
        "weak/report-64.json",
        "weak/conditioned-64.json",
        "swap/audit-0.json",
        "swap/audit-128.json",
        "swap/audit-192.json",
    ]:
        record(work / file, file)
    for arm in arms:
        for ext in ("json", "csv"):
            file = f"{arm}.{ext}"
            record(work / "public" / file, "training/" + file)
    if complete:
        assert sorted(arms) == sorted(["A", "B", "D0", "VR", "replay", "extra"])
        record(work / "refresh/audit.json", "refresh/audit.json")
        record(work / "confirm/report.json", "confirm/report.json")
    for name in [
        "controls",
        "drift",
        "motion",
        "repeat",
        "witness",
        "headroom",
        "separate",
        "results",
    ]:
        record(work / (name + ".json"), name + ".json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("arms", nargs="+")
    p.add_argument("--complete", action="store_true")
    run(**vars(p.parse_args()))
