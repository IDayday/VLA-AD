"""Archive an exact reviewed manuscript with rebuildable sources and verified review receipts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import zipfile

import pymupdf

TASK = Path(__file__).resolve().parents[1]
PAPER = TASK / "paper"
COMPILE = '''#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
mkdir -p build
export TEXINPUTS="$PWD/style:${TEXINPUTS:-}:"
export BSTINPUTS="$PWD/style:${BSTINPUTS:-}:"
"${LATEXMK:-latexmk}" -pdf -interaction=nonstopmode -halt-on-error -outdir=build manuscript.tex
'''


def sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def write(path, data):
    temp = path.with_name("." + path.name + ".partial")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def paper_files():
    files = []
    for pattern in ("*.tex","*.bib","figures/*.pdf","style/*.sty","style/*.bst"):
        files.extend(PAPER.glob(pattern))
    return sorted(files)


def archive(packet, output):
    manifest = load(packet / "manifest.json")
    if sha(PAPER/"build/manuscript.pdf") != manifest["pdf_sha256"]:
        raise ValueError("The working PDF differs from the signed reviewer packet")
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "manuscript.pdf"
    if destination.is_file() and sha(destination) != manifest["pdf_sha256"]:
        raise ValueError("A different PDF is already archived at the destination")
    shutil.copyfile(PAPER / "build/manuscript.pdf", destination)
    source = output / "manuscript-source.zip"
    temp = output / ".manuscript-source.partial"
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as z:
        for path in paper_files():
            z.write(path, path.relative_to(PAPER))
        z.writestr("compile.sh", COMPILE)
        z.writestr("README.txt","Anonymous ICML 2027 paper, references and appendix. Run bash compile.sh with TeX Live and latexmk.\n")
    with TemporaryDirectory(dir=TASK/"runtime", prefix="check-anonymous-source-") as d:
        checkout = Path(d)
        with zipfile.ZipFile(temp) as z:
            if z.testzip() is not None:
                raise ValueError("A source archive member is corrupt")
            z.extractall(checkout)
        with (checkout/"build.log").open("w") as log:
            subprocess.run(["bash", "compile.sh"], cwd=checkout,
                           env=dict(os.environ,LATEXMK="/mnt/workspace/latex-tools/bin/latexmk"),
                           stdout=log,stderr=subprocess.STDOUT, check=True)
        with pymupdf.open(destination) as original, pymupdf.open(checkout/"build/manuscript.pdf") as rebuilt:
            if len(original) != len(rebuilt) or len(original) != len(manifest["pages"]):
                raise ValueError("Source rebuild page count differs")
            for i, (a, b) in enumerate(zip(original, rebuilt, strict=True), 1):
                if a.get_text(sort=True) != b.get_text(sort=True) or a.get_pixmap(dpi=96).samples != b.get_pixmap(dpi=96).samples:
                    raise ValueError(f"Source rebuild differs on page {i}")
            pages = len(original)
    temp.replace(source)
    write(output/"source-verification.json", {"pdf_sha256":sha(destination),"source_zip_sha256":sha(source),"pages":pages,
          "selectable_text_identical_pages":pages,"raster_identical_pages_96dpi":pages,
          "body_and_reference_pages":[p["page"] for p in manifest["pages"] if p["section"]=="body"],
          "appendix_pages":[p["page"] for p in manifest["pages"] if p["section"]=="appendix"]})


def attach_reviews(output, iteration, blind, captures):
    paper_sha = sha(output/"manuscript.pdf")
    result = {"manuscript_sha256":paper_sha, "source_check":load(output/"source-verification.json"),"verdicts":{}}
    for phase, receipt, expected in (("iteration",iteration,{"iteration"}),("blind",blind,{"blind-a","blind-b"})):
        entry = load(receipt)
        if not entry["passed"] or entry["synthetic"] or entry["pdf_sha256"] != paper_sha or set(entry["reviews"])!=expected:
            raise ValueError(f"Missing same-PDF named review phase {phase}")
        result[phase+"_receipt"] = str(receipt.relative_to(TASK))
        for slot in sorted(expected):
            p = captures[slot]
            trace, review = load(p/"native-capture.json"), load(p/"review.json")
            if (sha(p/"native-capture.json")!=entry["reviews"][slot]["capture_sha256"] or trace["synthetic"] or not trace["eligible"]
                    or trace["pdf_sha256"]!=paper_sha or (phase=="blind" and (not trace["fresh_first_read"] or trace["history_before"]))):
                raise ValueError(f"Invalid genuine paper-only capture {slot}")
            result["verdicts"][slot] = {"recommendation":review["recommendation"], "thread_id":trace["thread_id"],
                "turn_id":trace["turn_id"], "first_read":trace["fresh_first_read"],
                "review":str((p/"review.json").relative_to(TASK)), "capture":str((p/"native-capture.json").relative_to(TASK))}
    if len(set(s["thread_id"] for s in result["verdicts"].values())) != 3:
        raise ValueError("Independent reviewer identities were reused")
    result["direct_first_read_passes"] = 2
    write(output/"acceptance.json",result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True,dest="operation")
    a=sub.add_parser("archive")
    a.add_argument("packet",type=Path)
    a.add_argument("output",type=Path)
    a=sub.add_parser("reviews")
    for key in ("output","iteration","blind","iteration_capture","blind_a","blind_b"):
        a.add_argument(key,type=Path)
    args=p.parse_args()
    if args.operation=="archive":
        archive(args.packet.resolve(),args.output.resolve())
    else:
        attach_reviews(args.output.resolve(),args.iteration.resolve(),args.blind.resolve(),
                       {"iteration":args.iteration_capture.resolve(),"blind-a":args.blind_a.resolve(),"blind-b":args.blind_b.resolve()})
