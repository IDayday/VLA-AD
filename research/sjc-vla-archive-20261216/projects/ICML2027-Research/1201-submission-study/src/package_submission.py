"""Build deterministic local submission archives using an explicit artifact allowlist."""
from pathlib import Path
import re
import shutil
from zipfile import ZIP_DEFLATED,ZipFile,ZipInfo

from study_common import TASK,digest,save

DELIVERY=TASK/"delivery"


def archive(destination,files):
    temp=destination.with_suffix(".building")
    names=set()
    with ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=8) as arc:
        for name,body in sorted(files.items()):
            info=ZipInfo(name,date_time=(2026,12,1,0,0,0))
            info.compress_type=ZIP_DEFLATED
            info.external_attr=0o100644<<16
            if name in names or name.startswith("/") or ".." in Path(name).parts:raise ValueError(name)
            names.add(name)
            arc.writestr(info,body)
    with ZipFile(temp) as test:
        if test.testzip() is not None or set(test.namelist())!=names:raise ValueError("Incomplete ZIP")
    temp.replace(destination)


def main():
    from study_common import load
    paper=TASK/"paper"
    package=TASK/"reproduction"
    for path in ("START-HERE.md","data/formal/manifest.json","benchmarks/data/manifest.json",
                 "data/paired-reactive/manifest.json","native_nuplan/camera-cohort.json"):
        if not (package/path).is_file():raise FileNotFoundError(path)
    cross=load(package/"benchmarks/data/manifest.json")
    if any(v["status"]!="available" for v in cross["benchmarks"].values()):raise ValueError("Missing cross-engine data")
    aux=(paper/"build/study.aux").read_text()
    main_pages=int(re.search(r"\\newlabel\{endmain\}\{\{[^}]+\}\{(\d+)\}",aux).group(1))
    if main_pages>8:raise ValueError("Eight-page scientific main text exceeded")
    DELIVERY.mkdir(exist_ok=True)
    shutil.copyfile(paper/"build/study.pdf",DELIVERY/"manuscript.pdf")
    source={f.name:f.read_bytes() for f in (paper/"study.tex",paper/"methods.bib",paper/"driving.bib")}
    for folder,ext in (("sections","*.tex"),("style","*"),("figures","*.pdf")):
        for f in (paper/folder).glob(ext):
            if f.is_file() and f.name!="development.tex":
                source[f.relative_to(paper).as_posix()]=f.read_bytes()
    source["README.md"]=(b"# Anonymous ICML 2027 manuscript\n\n"
        b"From this directory, run a LaTeX distribution with latexmk and pdfLaTeX.\n\n"
        b"```sh\nTEXINPUTS=./style: BSTINPUTS=./style: latexmk -pdf -halt-on-error study.tex\n```\n")
    archive(DELIVERY/"manuscript-source.zip",source)
    files={}
    private_strings=(b"/mnt/workspace",b"/mnt/data/",b"/mnt/yehr",b"/mnt/LLM_weight",b"/root/",b"dlcapsaa",b"dlcg9k5")
    for f in sorted(package.rglob("*")):
        if f.is_symlink():raise ValueError(f"Unexpected symbolic link {f}")
        if not f.is_file():continue
        name=f.relative_to(package).as_posix()
        if "__pycache__" in f.parts or f.name.startswith(".") or f.suffix not in (".md",".txt",".py",".json"):
            raise ValueError(f"Unexpected review-bundle file {name}")
        buf=f.read_bytes()
        if any(secret in buf for secret in private_strings):raise ValueError(f"Private infrastructure string in {name}")
        files[name]=buf
    archive(DELIVERY/"supplement.zip",files)
    hashes={f.name:{"sha256":digest(f),"bytes":f.stat().st_size} for f in [
        DELIVERY/"manuscript.pdf",DELIVERY/"manuscript-source.zip",DELIVERY/"supplement.zip"]}
    save(DELIVERY/"manifest.json",dict(main_pages=main_pages,manuscript_files=len(source),supplement_files=len(files),artifacts=hashes))
    print(main_pages,"main pages;",len(files),"supplement files",flush=True)


if __name__=="__main__":main()
