"""Build an immutable set of epoch-100 drivers from the published fixed/relative/limited implementations."""

from pathlib import Path
import hashlib
import argparse
import tempfile
import importlib.util

HERE = Path(__file__).resolve().parent
OBJECTIVES = ("fixed", "relative", "bounded")


def script(path):
    s = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def generate(base, root):
    base = base.resolve()
    with tempfile.TemporaryDirectory() as side:
        side = Path(side)
        script(base / "relative_driver.py").make(base, side / "relative")
        script(base / "bounded_driver.py").create(side / "bounded")
        for mode in OBJECTIVES:
            src = base if mode == "fixed" else side / mode
            path = root / mode
            path.mkdir(exist_ok=True, parents=True)

            def write(name, text, path=path):
                f = path / name
                if f.exists():
                    assert f.read_text() == text
                else:
                    f.write_text(text)
                if name.endswith(".py"):
                    compile(text, name, "exec")

            doc = (
                (HERE / "protocol.md").read_text()
                + "\n\n本次配置为 "
                + mode
                + "。计算目标取自第 50 轮对应的公开公式。训练帧和公共随机流采用本页设置。\n"
            )
            write("protocol.md", doc)
            train = (src / "train_pairs.py").read_text()
            audit = (src / "audit_training.py").read_text()
            anchor = "    selected = order["
            begin = train.index(anchor)
            end = train.index("    ids = around[selected]", begin)
            train = (
                train[:begin]
                + """    assert epoch == 100
    skip = np.random.default_rng(230719).choice(len(order),570,replace=False)
    others = np.setdiff1d(np.arange(len(order)), skip)
    selected = order[np.random.default_rng(271828).choice(others,2048,replace=False)]
    assert len(set(selected))==2048 and not set(selected) & set(order[skip])
"""
                + train[end:]
            )
            if mode == "fixed":
                train = train.replace(
                    "    d = draw(w, x, b, seed, j)",
                    "    seed += 2_000_006\n    d = draw(w, x, b, seed, j)",
                )
                train = train.replace(
                    "baseline=0.7,", "baseline=0.7,\n        sample_offset=2000006,"
                )
            else:
                train = train.replace("1_000_003", "2_000_006").replace(
                    "1000003", "2000006"
                )
                audit = audit.replace("1000003", "2000006")
            assert (
                train.count("seed += 2_000_006") == 1
                and train.count("sample_offset=2000006") == 1
            )
            audit = audit.replace(
                "    ids, pi = inputs(epoch)",
                '    assert epoch==cfg["epoch"]==100 and cfg["sample_offset"]==2000006\n    ids, pi = inputs(epoch)',
            )
            for name, text in (("train_pairs.py", train), ("audit_training.py", audit)):
                write(name, text.replace("default=50)", "default=100)"))
            check = (
                (base / "check_differences.py")
                .read_text()
                .replace("inputs(50)", "inputs(100)")
            )
            write("check_differences.py", check)
            digests = {
                s: hashlib.sha256((path / s).read_bytes()).hexdigest()
                for s in (
                    "train_pairs.py",
                    "audit_training.py",
                    "protocol.md",
                    "check_differences.py",
                )
            }
            write(
                "files.sha256", "".join(f"{sig}  {k}\n" for k, sig in digests.items())
            )
            print(mode, digests["train_pairs.py"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    args = p.parse_args()
    generate(args.source, args.target)
