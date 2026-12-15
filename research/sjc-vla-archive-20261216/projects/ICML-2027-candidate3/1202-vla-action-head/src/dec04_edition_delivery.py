"""Compile, seal and deliver the independent revised edition, retaining F's immutable receipts."""
import argparse
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED

from pack_labels import atomic_json
from residual_panel import ROOT,read,sha


EDITION=ROOT/"paper/edition-g"
PAPER=EDITION/"paper/replanning"
TOOLS=Path("/mnt/workspace/latex-tools")


def compile_source(folder,log):
    env={**os.environ,"PATH":str(TOOLS/"texlive/2026/bin/x86_64-linux")+":"+os.environ["PATH"],
         "TEXMFVAR":str(ROOT/"cache/tex-local"),"TEXMFCACHE":str(ROOT/"cache/tex-local")}
    with log.open("w") as f:subprocess.run(["bash","build.sh"],cwd=folder,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)


def check(label):
    import dec04_edition_tables
    dec04_edition_tables.PAPER=PAPER
    dec04_edition_tables.main()
    if EDITION.name=="edition-h":
        import dec04_attainable_edition
        dec04_attainable_edition.render(PAPER)
    compile_source(EDITION,ROOT/"cache"/(label+"-compile.log"))
    code=("from pathlib import Path; import sys;sys.path.insert(0,sys.argv[1]); "
          "import check_replanning_submission as c; c.PAPER=Path(sys.argv[2]); c.main()")
    subprocess.run([str(TOOLS/"pdf-venv/bin/python"),"-B","-c",code,str(ROOT/"src"),str(PAPER)],check=True)
    import seal_review_packet
    seal_review_packet.PAPER=PAPER/"build"
    seal_review_packet.main(label)


def package(label):
    receipt=read(PAPER/"build/selfcheck.json")
    copy=ROOT/"reviews/attachments"/label/"submission.pdf"
    digest=sha(copy)
    if digest!=receipt["pdf"] or digest!=sha(PAPER/"build/main.pdf"):
        raise ValueError("The compiled and issued editions differ")
    delivery=ROOT/"delivery"/label
    delivery.mkdir(exist_ok=True)
    if (delivery/"receipt.json").is_file():
        existing=read(delivery/"receipt.json")
        if existing["pdf_sha256"]!=digest or existing["source_zip_sha256"]!=sha(delivery/"latex-source.zip"):
            raise ValueError("Existing delivery no longer matches the seal")
        return
    names=[p for p in EDITION.rglob("*") if p.is_file() and "build" not in p.relative_to(EDITION).parts]
    allowed={".txt",".sh",".tex",".sty",".bst",".bib",".pdf"}
    if any(p.suffix not in allowed for p in names):raise ValueError("Unexpected files in source-only archive")
    with TemporaryDirectory(dir=ROOT/"cache",prefix="verify-edition-") as d:
        tmp=Path(d);archive=tmp/"latex-source.zip"
        with ZipFile(archive,"w",compression=ZIP_DEFLATED) as out:
            for p in sorted(names):
                info=ZipInfo(str(p.relative_to(EDITION)),date_time=(2026,12,4,0,0,0));info.external_attr=0o644<<16
                out.writestr(info,p.read_bytes(),compress_type=ZIP_DEFLATED,compresslevel=8)
        dest=tmp/"fresh"
        with ZipFile(archive) as z:z.extractall(dest)
        compile_source(dest,tmp/"isolated-compile.log")
        compare=("import sys,pymupdf,json,hashlib\n"
                 "def pages(f):return [hashlib.sha256(p.get_text().encode()).hexdigest() for p in pymupdf.open(f)]\n"
                 "a,b=map(pages,sys.argv[1:]);assert a==b;print(json.dumps(a))")
        pages=json.loads(subprocess.check_output([str(TOOLS/"pdf-venv/bin/python"),"-B","-c",compare,
                          str(copy),str(dest/"paper/replanning/build/main.pdf")],text=True))
        shutil.copyfile(copy,delivery/"manuscript.pdf");shutil.copyfile(archive,delivery/"latex-source.zip")
    output={"status":"PASS","label":label,"pdf_sha256":digest,"source_zip_sha256":sha(delivery/"latex-source.zip"),
            "pages":receipt["pages"],"last_main_page":receipt["last_main_body_page"],"citation_keys":receipt["citation_keys"],
            "recompiled_in_isolation":True,"matching_page_text_sha256":pages,
            "sources":{str(p.relative_to(EDITION)):sha(p) for p in names},"selfcheck":sha(PAPER/"build/selfcheck.json")}
    atomic_json(delivery/"receipt.json",output)
    print(label,digest,len(pages),len(names),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("seal","package"));p.add_argument("label")
    a=p.parse_args()
    if a.label.startswith("submission-h"):
        EDITION=ROOT/"paper/edition-h"
        PAPER=EDITION/"paper/replanning"
    (check if a.action=="seal" else package)(a.label)
