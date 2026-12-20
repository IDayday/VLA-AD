"""Export only aggregate reports and frozen digests. Never copy planner weights or raw traces."""

from pathlib import Path
import argparse
import hashlib
import json
import re
import shutil


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def bundle(src, dest, e=60, refit=True):
    code = Path(__file__).resolve().parent
    dest.mkdir(exist_ok=True, parents=True)
    seen = set()
    pins = {}
    counts = {}

    def put(relative):
        assert relative not in seen, relative
        seen.add(relative)
        file = src / relative
        txt = file.read_text()
        assert file.stat().st_size < 330000
        assert not re.search(r'/mnt/|/workspace/|/home/|"[a-f0-9]{16}"', txt)

        def examine(q):
            if isinstance(q, dict):
                assert not set(q).intersection(
                    {
                        "token",
                        "scenario_token",
                        "ids",
                        "password",
                        "hostname",
                        "private_path",
                    }
                )
                if "tokens" in q:
                    assert relative == "g19/table.json" and re.fullmatch(
                        "[a-f0-9]{64}", q["tokens"]
                    )
                for leaf in q.values():
                    examine(leaf)
            elif isinstance(q, list):
                assert len(q) < 1024
                for leaf in q:
                    examine(leaf)

        data = json.loads(txt)
        examine(data)
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, target)
        assert digest(file) == digest(target)
        return data

    for file in (
        "design",
        "readout-code",
        "deploy-code",
        "boundary",
        "mechanism/plan",
        "g19/code",
        "g19/gen",
        "g19/refit",
        "g19/rs",
        "g19/final",
    ):
        for line in (src / (file + ".sha256")).read_text().splitlines():
            h, name = line.split()
            name = Path(name).name
            assert (code / name).is_file() and h == digest(code / name), name
            if name in pins:
                assert pins[name] == h
            pins[name] = h
    for file in (
        "pool",
        "panel",
        "screen",
        "width",
        "direct-checks",
        "heads/fit",
        "frozen/index",
        "mechanism/training",
        "g19/table",
        "report/primary",
    ):
        put(file + ".json")
    for file in sorted((src / "report").glob("*/*.json")):
        put(str(file.relative_to(src)))
    for steps in (0, 125, 3325, 6650):
        if steps <= 665 * (e - 50):
            put(f"g19/check-{steps}.json")
    for arm in ("G0", "G1", "G2"):
        for item in ["config", "epoch55"] + (["epoch60"] if e == 60 else []):
            put(f"g19/train/{arm}/{item}.json")
        if e == 60:
            for item in ("resume", "config", "epoch60", "done"):
                put(f"g19/final/{arm}/{item}.json")
    for n in (256, 992):
        for epoch in range(50, e + 1, 5):
            for file in sorted((src / f"controls/{n}/{epoch}").glob("*.json")):
                if not refit and (
                    file.stem.startswith("refit-") or file.stem == "deployment-delta"
                ):
                    continue
                put(str(file.relative_to(src)))
            if epoch > 50:
                for name in ("repeated", "G1-minus-G0", "G2-minus-G0", "G2-minus-G1"):
                    put(f"mechanism/{n}/{epoch}/{name}.json")
    if refit:
        assert e == 60
        for arm in ("G0", "G2"):
            for name in ("fit", "heads/fit", "refit-proof"):
                put(f"g19/refit/{arm}/{name}.json")
    counts.update(epoch=e, refit=refit, files=len(seen), pins=pins)
    (dest / "run.json").write_text(json.dumps(counts, indent=2, allow_nan=False) + "\n")
    print(e, refit, len(seen), len(pins))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("src", type=Path)
    a.add_argument("dest", type=Path)
    a.add_argument("--e", type=int, choices=(55, 60), default=60)
    a.add_argument("--no-refit", dest="refit", action="store_false")
    bundle(**vars(a.parse_args()))
