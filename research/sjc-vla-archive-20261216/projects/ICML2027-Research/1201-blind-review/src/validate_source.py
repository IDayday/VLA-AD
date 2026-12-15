"""Rebuild the actual distributed source and compare paper content and page rasterization."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import mkdtemp
from zipfile import ZipFile

import pymupdf

R=Path(__file__).resolve().parents[1]
base=Path(mkdtemp(prefix="recompile-",dir=R/"tmp"))
d=R/"delivery"; src=base/"source"
with ZipFile(d/"manuscript-source.zip") as z:
    assert z.testzip() is None and all(not n.startswith("/") and ".." not in Path(n).parts for n in z.namelist())
    z.extractall(src)
tex=Path("/mnt/workspace/latex-tools/texlive/2026/bin/x86_64-linux")
env=dict(os.environ,PATH=str(tex)+":"+os.environ.get("PATH",""),TEXINPUTS="./style:",BSTINPUTS="./style:",BIBINPUTS=".:",
         TEXMFVAR=str(base/"var"),TEXMFCONFIG=str(base/"config"),TEXMFCACHE=str(base/"var"),XDG_CACHE_HOME=str(base/"cache"),
         TMPDIR=str(base))
with (base/"compile.log").open("w") as log:
    subprocess.run([str(tex/"latexmk"),"-pdf","-halt-on-error","-interaction=nonstopmode","study.tex"],cwd=src,env=env,
                   stdout=log,stderr=subprocess.STDOUT,check=True)
with pymupdf.open(d/"manuscript.pdf") as a,pymupdf.open(src/"study.pdf") as b:
    txt=[p.get_text() for p in a]
    assert len(a)==len(b) and txt==[p.get_text() for p in b]
    render=lambda p:sha256(p.get_pixmap(dpi=100,alpha=False).samples).hexdigest()
    assert [render(p) for p in a]==[render(p) for p in b]
    plain=" ".join(txt)
    assert a.metadata["author"]=="Anonymous Authors" and all(x in plain for x in ["AI Disclosure Statement","21.75","1,253","2,736","38,080","References"])
    assert all(x not in plain for x in ["AUTHORERR","??","/mnt/workspace","referee_a"])
    m=re.search(r"\\newlabel\{endmain\}\{\{[\w.]+\}\{(\d+)\}",(src/"study.aux").read_text())
    assert m and 1<=int(m[1])<=8 and "Overfull" not in (src/"study.log").read_text()
    manifest=json.loads((d/"manifest.json").read_bytes())
    receipt=dict(status="accepted",paper_sha256=sha256((d/"manuscript.pdf").read_bytes()).hexdigest(),
                 source_sha256=sha256((d/"manuscript-source.zip").read_bytes()).hexdigest(),pages=len(a),main_pages=int(m[1]),
                 all_page_text_identical=True,all_page_rasters_identical_at_dpi=100,author=a.metadata["author"],
                 title=a.metadata["title"],no_unresolved_references=True,source_member_count=manifest["artifacts"]["manuscript-source.zip"]["members"])
(R/"results/archive-source.json").write_text(json.dumps(receipt,indent=2)+"\n")
print(json.dumps(receipt))
