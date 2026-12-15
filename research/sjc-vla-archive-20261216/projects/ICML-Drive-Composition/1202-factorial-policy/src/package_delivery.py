"""Create the local anonymous replication archive from the reviewed paper and portable code only."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

root=Path(__file__).resolve().parents[1]
delivery=root/'delivery'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint",action="store_true",help="Package a dated research checkpoint with its current review status")
options=parser.parse_args()
expected=delivery/("checkpoint-manuscript.pdf" if options.checkpoint else "manuscript.pdf")
if not expected.is_file():
    raise SystemExit("Copy the exact designated manuscript before packaging")
files={expected:'manuscript.pdf'}
for p in (delivery/'replication').rglob('*'):
    if p.is_file() and '__pycache__' not in p.parts:files[p]=str(p.relative_to(delivery))
for p in (root/'paper/sections').glob('*.tex'):files[p]='tex/sections/'+p.name
for name in ('manuscript.tex','formal.bib','references.bib'):
    files[root/'paper'/name]='tex/'+name
for p in (root/'paper/figs').glob('*.pdf'):files[p]='tex/figs/'+p.name
for p in (root/'paper/style').iterdir():
    if p.suffix in ('.sty','.bst'):files[p]='tex/style/'+p.name
content="""This is a local research verification package. The reviewed anonymous paper includes
its appendix. For outcome and trajectory reproduction see replication/README.md.
To build the paper in a standard TeX Live environment, from tex/ set
TEXINPUTS=./style: and BSTINPUTS=./style: and run latexmk -pdf manuscript.tex.
Underlying licensed assets are not bundled.
"""
if options.checkpoint:
    content=content.replace("reviewed anonymous paper","checkpoint anonymous paper")
archive=delivery/("checkpoint-replication.zip" if options.checkpoint else "anonymous-replication.zip")
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as bundle:
    bundle.writestr('README.txt',content)
    for path,name in sorted(files.items(),key=lambda pair:pair[1]):bundle.write(path,name)
with zipfile.ZipFile(archive) as bundle:
    if bundle.testzip() is not None:raise ValueError('CRC verification failed')
    if hashlib.sha256(bundle.read("manuscript.pdf")).digest()!=hashlib.sha256(expected.read_bytes()).digest():
        raise ValueError('incorrect paper packed')
record={'file':archive.name,'files':len(files)+1,'bytes':archive.stat().st_size,
        'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
        'paper_sha256':hashlib.sha256(expected.read_bytes()).hexdigest()}
(delivery/('checkpoint-package.json' if options.checkpoint else 'package.json')).write_text(json.dumps(record,indent=2))
print(record)
