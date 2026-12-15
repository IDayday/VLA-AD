"""Rebuild the delivered anonymous source and compare every rendered page with its PDF."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import pymupdf
from reading_draft import T, OUT, sha
import json

def main():
    pdf=OUT/"manuscript.pdf";src=OUT/"manuscript-source.zip";manifest=json.loads((OUT/"version.json").read_bytes())
    hp,hz=sha(pdf),sha(src)
    if (hp,hz)!=(manifest["reading_copy_sha256"],manifest["source_zip_sha256"]):raise ValueError("Reading version and files differ")
    with TemporaryDirectory(dir=T/"runtime/edge-evening",prefix="source-check-") as tmp:
        folder=Path(tmp)
        with ZipFile(src) as z:
            if z.testzip() is not None or any(Path(i).is_absolute() or ".." in Path(i).parts for i in z.namelist()):raise ValueError("Malformed anonymous archive")
            z.extractall(folder)
        with (folder/"revision-build.log").open("w") as output:
            subprocess.run(["bash","compile.sh"],cwd=folder,env=dict(os.environ,LATEXMK="/mnt/workspace/latex-tools/bin/latexmk"),stdout=output,stderr=subprocess.STDOUT,check=True)
        with pymupdf.open(pdf) as d1,pymupdf.open(folder/"build/manuscript.pdf") as d2:
            if len(d1)!=len(d2):raise ValueError("Source rebuild length differs")
            snippets=[]
            for i,(a,b) in enumerate(zip(d1,d2,strict=True),1):
                if a.get_text(sort=True)!=b.get_text(sort=True) or a.get_pixmap(dpi=96).samples!=b.get_pixmap(dpi=96).samples:raise ValueError(f"Source rebuild changed page {i}")
                snippets.append(a.get_text())
            pages=len(d1)
            app=[n for n,text in enumerate(snippets,1) if any(line.startswith("A. ") for line in text.splitlines())]
            if not app:raise ValueError("Appendix start not detected")
            start=app[0]
            references=next((n for n,text in enumerate(snippets[:start-1],1)
                             if any(line.strip()=="References" for line in text.splitlines())),None)
            if references is None or references>8:raise ValueError("Main text exceeds eight pages or references are missing")
    if sha(pdf)!=hp or sha(src)!=hz:raise ValueError("Manuscript changed during independent build")
    data=dict(pdf_sha256=hp,source_zip_sha256=hz,pages=pages,selectable_text_identical_pages=pages,raster_identical_pages_96dpi=pages,
              main_text_pages=list(range(1,references+1)),reference_pages=list(range(references,start)),
              body_and_references=list(range(1,start)),appendix=list(range(start,pages+1)))
    (OUT/"source-verification.json").write_text(json.dumps(data,indent=2)+"\n")
    print(pages,start,hp)
if __name__=="__main__":main()
