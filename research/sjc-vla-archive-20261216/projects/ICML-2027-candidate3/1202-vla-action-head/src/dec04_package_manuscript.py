"""Package a frozen anonymous PDF and a portable, build-tested LaTeX source archive."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import zipfile

from residual_panel import ROOT,read,sha

PAPER=ROOT/"paper/replanning"
TOOLS=Path("/mnt/workspace/latex-tools")
BUILD=r'''#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/paper/replanning"
export TEXINPUTS=".:../:../../cache/tex-deps//:" BIBINPUTS=".:../:" BSTINPUTS=".:../:"
mkdir -p build
latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build main.tex
'''


def files():
    used={ROOT/"paper/references.bib",ROOT/"paper/icml2027.bst"}
    for line in (PAPER/"build/main.fls").read_text().splitlines():
        if not line.startswith("INPUT "):continue
        p=(PAPER/line[6:]).resolve()
        if p.is_relative_to(ROOT) and not p.is_relative_to(PAPER/"build") and p.suffix in (".sty",".bst",".bib",".tex",".pdf",".def",".cls"):
            used.add(p)
    if not {PAPER/"main.tex",PAPER/"appendix.tex",ROOT/"paper/icml2027.sty"}.issubset(used):
        raise ValueError("TeX recorder is incomplete")
    return sorted(used)


def package(label):
    if not re.fullmatch(r"submission-[a-z][a-z0-9-]*",label):raise ValueError("Invalid frozen submission label")
    attachment=ROOT/"reviews/attachments"/label/"submission.pdf"
    check=read(PAPER/"build/selfcheck.json")
    if sha(attachment)!=check["pdf"] or sha(PAPER/"build/main.pdf")!=check["pdf"]:
        raise ValueError("The live and frozen anonymous files differ")
    dest=ROOT/"delivery"/label;dest.mkdir(parents=True,exist_ok=True)
    archive=dest/"latex-source.zip"
    with TemporaryDirectory(dir=ROOT/"cache",prefix="portable-paper-") as tmp:
        work=Path(tmp);copied=files()
        for source in copied:
            p=work/source.relative_to(ROOT);p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,p)
        (work/"build.sh").write_text(BUILD)
        (work/"README.txt").write_text("Run bash build.sh with TeX Live 2026 and latexmk on PATH. The compiled manuscript is paper/replanning/build/main.pdf.\n")
        included=sorted([p for p in work.rglob("*") if p.is_file()])
        zip_path=work/"source.zip"
        with zipfile.ZipFile(zip_path,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
            for p in included:z.write(p,arcname=str(p.relative_to(work)))
        env=dict(os.environ,PATH=str(TOOLS/"texlive/2026/bin/x86_64-linux")+":"+os.environ["PATH"],
                 TEXMFVAR=str(work/"tex-cache"),TEXMFCACHE=str(work/"tex-cache"))
        with (work/"compile.log").open("w") as f:
            subprocess.run(["bash","build.sh"],cwd=work,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        script=("import sys,pymupdf,hashlib,json\n"
                "def content(f):\n d=pymupdf.open(f);return [hashlib.sha256(p.get_text().encode()).hexdigest() for p in d]\n"
                "a,b=map(content,sys.argv[1:]);assert a==b;print(json.dumps(a))")
        hashes=json.loads(subprocess.check_output([str(TOOLS/"pdf-venv/bin/python"),"-B","-c",script,
                              str(attachment),str(work/"paper/replanning/build/main.pdf")],text=True))
        if (dest/"receipt.json").exists() and read(dest/"receipt.json")["pdf_sha256"]!=sha(attachment):
            raise ValueError("A previously frozen delivery differs")
        shutil.copyfile(zip_path,archive);shutil.copyfile(attachment,dest/"manuscript.pdf")
        receipt={"status":"PASS","label":label,"pdf_sha256":sha(attachment),"source_zip_sha256":sha(archive),
                 "pages":check["pages"],"last_main_page":check["last_main_body_page"],
                 "recompiled_in_isolation":True,"matching_page_text_sha256":hashes,
                 "sources":{str(p.relative_to(ROOT)):sha(p) for p in copied}}
        (dest/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(label,sha(attachment),archive.stat().st_size,len(hashes),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("label");package(p.parse_args().label)
