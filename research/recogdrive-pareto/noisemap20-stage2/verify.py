"""Verify the complete published package offline with the standard library."""
from pathlib import Path
import ast, hashlib, json, re, subprocess, sys

root = Path(__file__).resolve().parent


def verify():
    assert __debug__
    manifest = root / "files.sha256"
    entries = {r[66:]: r[:64] for r in manifest.read_text().splitlines()}
    files = {
        str(p.relative_to(root)): p
        for p in root.rglob("*")
        if p.is_file() and p != manifest and "__pycache__" not in p.parts
    }
    assert files.keys() == entries.keys(), files.keys() ^ entries.keys()
    for name, p in files.items():
        assert not p.is_symlink()
        assert p.suffix in {
            ".py",
            ".md",
            ".json",
            ".svg",
            ".csv",
            ".sh",
            ".sha256",
        }, name
        data = p.read_bytes()
        assert hashlib.sha256(data).hexdigest() == entries[name], name
        txt = data.decode()
        if p.suffix == ".py":
            ast.parse(txt, filename=name)
        if p.suffix == ".json":
            json.loads(
                txt, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x))
            )
        if p.suffix in (".json", ".csv", ".svg", ".md"):
            assert not re.search(
                r'/(?:mnt|home|root|workspace)/|dlc[a-z0-9]{12,}|WM_zhang|"[a-f0-9]{16}"',
                txt,
            ), name
        if p.suffix == ".md":
            for url in re.findall(r"\]\(([^)\s]+)\)", txt):
                if url.startswith(("http:", "https:", "#")):
                    continue
                assert (p.parent / url.split("#")[0]).exists(), (name, url)
    subprocess.run([sys.executable, "-IB", "render.py", "--check"], cwd=root / "sft", check=True)
    tests = sorted(root.glob("*/verify*.py"))
    for t in tests:
        subprocess.run([sys.executable, "-IB", t.name], cwd=t.parent, check=True)
    subprocess.run(
        [sys.executable, "-IB", "timeline.py", "timeline.json"],
        cwd=root / "runtime",
        check=True,
    )
    print("PASS", len(files), "files,", len(tests), "verifiers and checkpoint timeline")


if __name__ == "__main__":
    verify()
