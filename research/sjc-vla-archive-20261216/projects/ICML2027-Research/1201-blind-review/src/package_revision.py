"""Build reproducible manuscript and anonymous numerical archives from the frozen assets."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

R = Path(__file__).resolve().parents[1]
T = R.parent / "1201-submission-study"
DIGEST = lambda b: sha256(b).hexdigest()
SECRET_MARKERS = (b"/mnt/workspace/", b"/mnt/sjc_workspace/", b"/mnt/yehr_workspace/", b"/root/",
                  b"dlcapsaa397jh5ti", b"dlcg9k5xnudm0dsu", b"gpt-6.", b"@aliyun", b"sk-proj-")


def put(mapping, name, values):
    path = PurePosixPath(name)
    assert not path.is_absolute() and ".." not in path.parts and name not in mapping
    if path.suffix in (".md", ".py", ".json", ".tex", ".bib", ".txt", ".sty", ".bst"):
        for marker in SECRET_MARKERS:
            if marker in values:
                raise ValueError(f"Local/private reference in {name}: {marker!r}")
    mapping[name] = values


def pack(path, files):
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=7) as archive:
        for name, data in sorted(files.items()):
            zi = ZipInfo(name, (2026, 12, 1, 0, 0, 0))
            zi.compress_type = ZIP_DEFLATED
            zi.external_attr = 0o100644 << 16
            archive.writestr(zi, data, compresslevel=7)
    with ZipFile(path) as archive:
        assert archive.testzip() is None and set(archive.namelist()) == set(files)
    return {"sha256": DIGEST(path.read_bytes()), "bytes": path.stat().st_size, "members": len(files)}


def tree(files, root, prefix):
    for path in sorted(root.rglob("*")):
        if path.is_file():
            if path.is_symlink() or "__pycache__" in path.parts or path.suffix == ".pyc":
                raise ValueError(f"Unexpected file in portable package: {path.name}")
            put(files, f"{prefix}/{path.relative_to(root).as_posix()}", path.read_bytes())


def main():
    p=ArgumentParser();p.add_argument("--pdf", type=Path, required=True);p.add_argument("--folder", type=Path, required=True)
    args=p.parse_args()
    out=args.folder;out.mkdir(exist_ok=True, parents=True)
    files={}; paper=R/"paper"
    for name in ("study.tex","driving.bib","methods.bib","README.md"):
        put(files,name,(paper/name).read_bytes())
    for name in ("figures","sections","style"):
        tree(files,paper/name,name)
    src=pack(out/"manuscript-source.zip",files)
    original_objects={}
    with ZipFile(T/"delivery/supplement.zip") as previous:
        for name in previous.namelist():
            put(original_objects,"BASE-STUDY.md" if name=="START-HERE.md" else name,previous.read(name))
    files=original_objects
    put(files,"START-HERE.md",(R/"release/SUPPLEMENT.md").read_bytes())
    put(files,"matched-proof/README.md",(R/"release/MATCHED-README.md").read_bytes())
    for name in ("matched_order","headroom","witness_display","threshold_theorem","witness_figure"):
        put(files,f"matched-proof/{name}.py",(R/"revision"/(name+".py")).read_bytes())
    for name in ("matched_order","headroom","witness-display","single-lead-theorem"):
        put(files,f"matched-proof/measured/{name}.json",(R/"results"/(name+".json")).read_bytes())
    for local, dest in (("gap-axis/package","known-gap"),("fresh-menus/package","fresh-native"),
                        ("learning/anonymous-reproduction","hard-learner"),("menu-link","menu-link")):
        base=R/"results"/local
        if not (base/"README.md").is_file(): raise FileNotFoundError(base/"README.md")
        tree(files,base,dest)
    # Set wrapper defaults to the names used inside this standalone ZIP.
    link_source="menu-link/verify_links.py";link_doc="menu-link/README.md"
    files[link_source]=files[link_source].replace(b"../fresh-menus/package",b"../fresh-native").replace(b"../learning/anonymous-reproduction/board.npz",b"../hard-learner/board.npz")
    files[link_doc]=files[link_doc].replace(b"../methods --board ../learning/board.npz",b"../fresh-native --board ../hard-learner/board.npz")
    hashfile={n:DIGEST(data) for n,data in sorted(files.items())}
    put(files,"ARCHIVE_SHA256.json",(json.dumps(hashfile,indent=2)+"\n").encode())
    supplement=pack(out/"supplement.zip",files)
    pdf=args.pdf.read_bytes()
    target=out/"manuscript.pdf"
    if target.exists() and target.read_bytes()!=pdf:raise ValueError("Refusing to replace an existing presented PDF")
    target.write_bytes(pdf)
    manifest={"artifacts":{"manuscript.pdf":{"sha256":DIGEST(pdf),"bytes":len(pdf)},"manuscript-source.zip":src,"supplement.zip":supplement}}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest))


if __name__=="__main__":
    main()
