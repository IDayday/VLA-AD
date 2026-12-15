"""Expose only a fixed anonymous PDF and faithful page views through an opaque temporary desk."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import secrets
import shutil

import pymupdf


def main():
    cli=ArgumentParser()
    cli.add_argument("pdf",type=Path)
    cli.add_argument("receipt",type=Path)
    args=cli.parse_args()
    if args.receipt.exists():
        raise FileExistsError(args.receipt)
    desk=Path("/dev/shm")/("paper-"+secrets.token_hex(9))
    desk.mkdir(mode=0o700)
    out=desk/"paper.pdf"
    shutil.copyfile(args.pdf,out)
    doc=pymupdf.open(out)
    blocks=[]
    for i,page in enumerate(doc,1):
        text=[]
        for block in page.get_text("blocks"):
            if block[6]!=0:continue
            value=block[4].strip()
            if block[2]<49 and all(line.strip().isdigit() for line in value.splitlines()):continue
            if block[1]>726 and value==str(i):continue
            text.append(value)
        blocks.append(f"--- PDF page {i} ---\n"+"\n\n".join(text))
        page.get_pixmap(matrix=pymupdf.Matrix(1.55,1.55),alpha=False).save(desk/f"p{i:02d}.png")
    for i in range(0,len(blocks),3):
        (desk/f"text-{i+1:02d}.txt").write_text("\n\n".join(blocks[i:i+3])+"\n")
    for f in desk.iterdir():f.chmod(0o444)
    desk.chmod(0o555)
    args.receipt.parent.mkdir(parents=True,exist_ok=True)
    data=dict(pdf_sha256=sha256(out.read_bytes()).hexdigest(),pages=len(doc),desk=str(desk),
              text_files=sorted(p.name for p in desk.glob("text-*.txt")),page_image_dpi=111.6)
    args.receipt.write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps(data))


if __name__=="__main__":main()
