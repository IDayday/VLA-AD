"""Verify the actual submission ZIPs, the PDF, the formal report and the native witnesses."""
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
from urllib.parse import unquote,urlsplit
from zipfile import ZipFile

from study_common import PROJECT,TASK,digest,load,save


class References(HTMLParser):
    def __init__(self):
        super().__init__()
        self.anchors=[]
        self.links=[]

    def handle_starttag(self,tag,attrs):
        values=dict(attrs)
        if "id" in values:self.anchors.append(values["id"])
        if tag in ("a","img"):
            self.links.append(values.get("href",values.get("src","")))


def main():
    delivery=TASK/"delivery"
    manifest=load(delivery/"manifest.json")
    for name,record in manifest["artifacts"].items():
        if digest(delivery/name)!=record["sha256"] or (delivery/name).stat().st_size!=record["bytes"]:
            raise ValueError("Published artifact changed: "+name)
    base=Path(mkdtemp(prefix="submission-check-",dir=TASK/"tmp"))
    paper, supplement=base/"source",base/"supplement"
    for zipname,folder in (("manuscript-source.zip",paper),("supplement.zip",supplement)):
        with ZipFile(delivery/zipname) as arc:
            if arc.testzip() or any(Path(n).is_absolute() or ".." in Path(n).parts for n in arc.namelist()):
                raise ValueError("Unsafe or damaged ZIP "+zipname)
            arc.extractall(folder)
    output=base/"outputs"
    output.mkdir()
    env=os.environ.copy()
    env.pop("PYTHONPATH",None)
    env.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1",
               XDG_CACHE_HOME=str(base/"cache"),MPLCONFIGDIR=str(base/"cache"))
    def execute(name):
        programs={"finite":["test_small.py"],
                  "main":["replay.py","--data","data/formal","--output",str(output/"main.json")],
                  "bounds":["certificate_bounds.py","--data","data/formal","--workers","2","--output",str(output/"bounds.json")],
                  "benchmarks":["benchmarks/reproduce.py","--require-all","--output",str(output/"benchmarks.json")],
                  "paired":["paired_decisions.py","--output",str(output/"paired.json")]}
        cwd=supplement;args=[sys.executable,"-I","-B",*programs.get(name,[])];current=env.copy()
        if name=="source":
            cwd=paper
            texbin=Path("/mnt/workspace/latex-tools/texlive/2026/bin/x86_64-linux")
            current.update(PATH=str(texbin)+os.pathsep+current.get("PATH",""),TEXINPUTS="./style:",BSTINPUTS="./style:",
                           BIBINPUTS=".:",TEXMFVAR=str(base/"texcache"),TEXMFCONFIG=str(base/"texconfig"))
            args=[str(texbin/"latexmk"),"-pdf","-halt-on-error","-interaction=nonstopmode","study.tex"]
        with (output/(name+".log")).open("w") as log:
            subprocess.run(args,cwd=cwd,env=current,stdout=log,stderr=subprocess.STDOUT,check=True)
        return name
    with ThreadPoolExecutor(max_workers=3) as pool:
        ran=list(pool.map(execute,("source","main","finite","benchmarks","paired","bounds")))
    if load(output/"main.json")["summary"]!=load(TASK/"results/reproduction-formal.json")["summary"]:
        raise ValueError("Isolated primary-table result differs")
    if load(output/"benchmarks.json")!=load(TASK/"results/portable-cross-engine-final.json"):
        raise ValueError("Isolated extended results differ")
    if load(output/"paired.json")!=load(TASK/"results/reactive-vla/summary.json"):
        raise ValueError("Isolated paired-camera results differ")
    def minima(file):
        return {r["case"]:{k:{t:c["count"] for t,c in family.items()} for k,family in r["proofs"].items()}
                for r in load(file)["cases"]}
    if minima(output/"bounds.json")!=minima(TASK/"results/certificate-bounds-formal.json"):
        raise ValueError("Isolated exact numerical certificates differ")
    pdf_python="/mnt/workspace/latex-tools/pdf-venv/bin/python"
    verify_pdf="""from pathlib import Path
import json,sys,pymupdf
a,b=[pymupdf.open(v) for v in sys.argv[1:]]
x=[p.get_text() for p in a];y=[p.get_text() for p in b]
assert len(x)==len(y) and x==y
raw=' '.join(x)
assert 'AUTHORERR' not in raw and '??' not in raw and 'AI Disclosure Statement' in raw
assert all(t in raw for t in ('1,620','2,736','198.59','1,004','0.286','References'))
assert a.metadata['author']=='Anonymous Authors'
print(json.dumps(dict(pages=len(x),title=a.metadata['title'],author=a.metadata['author'],text_identical=True)))
"""
    pdf=json.loads(subprocess.check_output([pdf_python,"-I","-B","-c",verify_pdf,str(delivery/"manuscript.pdf"),str(paper/"study.pdf")],text=True,env=env))
    report=PROJECT/"doc/work-output/1201-submission-study/index.html"
    info=References();info.feed(report.read_text())
    if len(set(info.anchors))!=len(info.anchors):raise ValueError("Duplicate report section id")
    for ref in info.links:
        parsed=urlsplit(ref)
        if parsed.scheme or parsed.netloc:continue
        if parsed.path:
            dest=(report.parent/unquote(parsed.path)).resolve()
            if not dest.exists() or not dest.is_relative_to(PROJECT):raise ValueError("Missing report evidence "+ref)
        elif parsed.fragment not in info.anchors:raise ValueError("Broken table of contents "+ref)
    for required in ("2,736","1,442","84","57","0.286","30.7%"):
        if required not in report.read_text():raise ValueError("Missing main report evidence "+required)
    native_state=load(TASK/"tmp/native-release-checked/case-01.json")
    native_camera=load(TASK/"tmp/native-camera-release-checked/case-01.json")
    if native_state["cells"]!=42 or not native_state["exact_geometry"] or native_camera["cells"]!=60 or not native_camera["exact_winner"]:
        raise ValueError("Incomplete independent native rerun")
    status=load(TASK/"monitor/live-summary.json")["tasks"]
    bad={n:v for n,v in status.items() if n not in ("smart-accept","smart-confirm") and v!="COMPLETE"}
    if bad:raise ValueError("Unexpected pool completion state "+str(bad))
    out=dict(status="accepted",rebuild=pdf,main_pages=manifest["main_pages"],isolated_checks=ran,
             equality=dict(whole_HUG=True,certificate_minima=True,seven_cross_engine_panels=True,reactive_camera=True),
             report_links=len(info.links),report_anchor_count=len(info.anchors),
             native_reexecuted_cells={"state":42,"camera":60},pool_successful_scientific_stages=sum(s=="COMPLETE" for s in status.values()),
             superseded_stages={n:status[n] for n in ("smart-accept","smart-confirm")},files=manifest["artifacts"],
             isolation_output=str(output.relative_to(TASK)),html_sha256=digest(report))
    save(TASK/"results/submission-acceptance.json",out)
    print(json.dumps(out,indent=2),flush=True)


if __name__=="__main__":main()
