"""Archive exact revised-edition reviews and promote only twice-accepted identical files."""
import argparse
import asyncio
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re

from dec04_blind_review_audit import PARENT,child
from dec04_record_reviews import finals
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha


LEDGER=ROOT/"reviews/ledger"
ACCEPT={"Weak Accept","Accept","Strong Accept"}
RATINGS=ACCEPT|{"Borderline","Reject","Weak Reject","Strong Reject"}


def record(name,label,phase,index,rating,confidence,previous):
    who=asyncio.run(child(name))
    if (who["parentThreadId"],who["model"],who["reasoningEffort"],who["forkedFromId"])!=(PARENT,"gpt-6.2-astra","max",None):
        raise ValueError("Reviewer configuration differs")
    answers=finals(who)
    if len(answers)!=index+1 or (phase=="direct" and (index!=0 or previous)):
        raise ValueError("First-read and revision turns may not be interchanged")
    at,body=answers[index]
    words=body.replace("*","")
    tail=words[-1400:]
    hits=re.findall(r"(?i)(?:strong accept|weak accept|weak reject|strong reject|borderline|\baccept\b|\breject\b)",tail)
    explicit=re.findall(r"(?i)recommendation[ \t　:：]*(strong accept|weak accept|weak reject|strong reject|borderline|accept|reject)\b",words)
    stated=explicit[-1] if explicit else (hits[-1] if hits else "")
    ratings_window=words if explicit else tail
    if stated.lower()!=rating.lower() or not re.search(rf"(?<!\d){confidence}\s*[/／]\s*5(?!\d)",ratings_window):
        raise ValueError("The stated recommendation or confidence is absent from the review conclusion")
    allowed=[ROOT/"reviews/attachments"/p/"submission.pdf" for p in [*previous,label]]
    for p in allowed:
        if sha(p)!=read(LEDGER/(p.parent.name+".json"))["pdf"]:raise ValueError("Issued material changed")
    paths_ok=set(map(str,allowed))|{"/mnt/workspace/latex-tools/pdf-venv/bin/python","/mnt/workspace/latex-tools/bin/pdftotext"}
    calls=[]
    with Path(who["path"]).open() as f:
        for line in f:
            row=json.loads(line);e=row.get("payload",{})
            if row["timestamp"]>at or row["type"]!="response_item" or e.get("type") not in ("function_call","custom_tool_call"):continue
            command=e.get("input",e.get("arguments",""))
            # A shell working directory in the tool envelope is not a file read.
            cwd_pattern=r"""(?<!\w)(?:workdir|"workdir"|'workdir')\s*:\s*(['"])(%s)\1""" % re.escape(str(ROOT.parent))
            examined=re.sub(cwd_pattern,"",command)
            paths=sorted(set(re.findall(r"/mnt/[a-zA-Z0-9._/\-]+",examined)))
            other=sorted(set(paths)-paths_ok)
            flagged=[s for s in ("web__run","search_query","listdir(","glob(","os.walk(","collaboration.","curl ","wget ") if s in command]
            calls.append({"tool":e["name"],"command_sha256":hashlib.sha256(command.encode()).hexdigest(),
                          "working_directory":str(ROOT.parent) if examined!=command else None,
                          "workspace_paths":paths,"outside_authorized_paths":other,"additional_read_indicators":flagged})
    if (not any(str(allowed[-1]) in r["workspace_paths"] for r in calls) or
            any(r["outside_authorized_paths"] or r["additional_read_indicators"] for r in calls)):
        raise ValueError("The material-access trace needs manual examination")
    key=name+"-"+label
    access=LEDGER/(key+"-access.json")
    proof={"status":"PASS","thread_id":who["id"],"parent_thread_id":PARENT,"forked_from":None,"model":who["model"],
           "reasoning_effort":"max","permitted_paper_versions":[p.parent.name for p in allowed],"tool_calls":calls,
           "paper_sha256":sha(allowed[-1]),"through":at}
    atomic_json(access,proof)
    folder=ROOT/"reviews"/("revised-direct" if phase=="direct" else "revised-round-one");folder.mkdir(exist_ok=True)
    review=folder/(key+".md")
    text=body.rstrip("\n")+"\n"
    if review.exists() and review.read_text()!=text:raise ValueError("Existing review text differs")
    review.write_text(text)
    rec={"reviewer":name,"thread":who["id"],"model":who["model"],"reasoning":"max","packet":label,
        "pdf":sha(allowed[-1]),"rating":rating,"confidence":confidence,"direct_first_read":phase=="direct",
        "accepted":rating in ACCEPT,"turn_number":index+1,"recorded_utc":at,"review":str(review.relative_to(ROOT)),
        "review_sha256":sha(review),"raw_final_text_sha256":hashlib.sha256(body.encode()).hexdigest(),
        "access":str(access.relative_to(ROOT))}
    atomic_json(LEDGER/(key+"-decision.json"),rec)
    print(key,rec["rating"],rec["confidence"],len(calls),flush=True)


def promote(label,stage,readers):
    bundle=ROOT/"delivery"/label
    paper=sha(bundle/"manuscript.pdf");sources=read(bundle/"receipt.json")
    if (paper!=sources["pdf_sha256"] or sources["source_zip_sha256"]!=sha(bundle/"latex-source.zip")
            or not sources["recompiled_in_isolation"]):raise ValueError("Unverified compiled manuscript")
    records=[read(LEDGER/(name+"-"+label+"-decision.json")) for name in (stage,*readers)]
    if (len(readers)!=2 or len({r["thread"] for r in records})!=3 or
            any(r["pdf"]!=paper or not r["accepted"] or r["model"]!="gpt-6.2-astra" or r["reasoning"]!="max" for r in records)):
        raise ValueError("Incorrect same-file acceptance evidence")
    if records[0]["direct_first_read"] or any(r["turn_number"]!=1 or not r["direct_first_read"] for r in records[1:]):
        raise ValueError("The stage-one review does not count toward the two direct first reads")
    for r in records:
        if sha(ROOT/r["review"])!=r["review_sha256"] or read(ROOT/r["access"])["status"]!="PASS":
            raise ValueError("Changed review or incomplete access audit")
    output={"status":"PASS","paper_sha256":paper,"label":label,"stage_one":records[0],
            "same_file_direct_accepts":2,"direct_reviews":records[1:],"source_zip_sha256":sources["source_zip_sha256"],
            "verified_at_utc":datetime.now(timezone.utc).isoformat(),"external_submission":False}
    atomic_json(bundle/"review-acceptance.json",output)
    atomic_json(ROOT/"delivery/preferred-manuscript.json",{"label":label,"paper":paper,
           "acceptance":str((bundle/"review-acceptance.json").relative_to(ROOT)),
           "receipt_sha256":sha(bundle/"review-acceptance.json")})
    print(label,paper,[(r["rating"],r["confidence"]) for r in records],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);subs=p.add_subparsers(dest="action",required=True)
    rec=subs.add_parser("record")
    for k in ("name","label","phase","rating"):rec.add_argument(k)
    rec.add_argument("confidence",type=int);rec.add_argument("--index",type=int,default=0);rec.add_argument("--previous",nargs="*",default=[])
    use=subs.add_parser("promote");use.add_argument("label");use.add_argument("stage");use.add_argument("readers",nargs=2)
    a=p.parse_args()
    if a.action=="record":
        if a.phase not in ("direct","iterative") or a.rating not in RATINGS or a.confidence not in range(1,6):p.error("Invalid rating arguments")
        record(a.name,a.label,a.phase,a.index,a.rating,a.confidence,a.previous)
    else:promote(a.label,a.stage,a.readers)
