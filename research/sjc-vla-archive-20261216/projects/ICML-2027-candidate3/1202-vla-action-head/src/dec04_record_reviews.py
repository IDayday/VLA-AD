"""Archive exact visible referee conclusions and verify the matching-hash direct acceptances."""
import asyncio
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
from dec04_blind_review_audit import child
from residual_panel import ROOT,read,sha

REG=[("blind_referee_1204a","submission-e","reviews/direct-e/first-read-a.md"),
     ("blind_referee_1204b","submission-f","reviews/direct-f/first-read-b.md"),
     ("blind_referee_1204c","submission-f","reviews/direct-f/first-read-c.md")]


def finals(agent):
    messages=[]
    for entry in Path(agent["path"]).open():
        row=json.loads(entry);p=row["payload"]
        if (row["type"],p.get("type"),p.get("role"),p.get("phase"))==("response_item","message","assistant","final_answer"):
            messages.append((row["timestamp"],"".join(c["text"] for c in p["content"] if c["type"]=="output_text")))
    return messages


def main():
    history=[];ledger=ROOT/"reviews/ledger"
    for name,label,output in REG:
        source=asyncio.run(child(name));results=finals(source)
        if len(results)!=1:raise ValueError("A direct reviewer must have exactly one completed first read")
        at,raw=results[0]
        if not re.search(r"Weak accept",raw,re.I) or not re.search(r"4\s*/\s*5",raw):
            raise ValueError("The recorded recommendation or confidence differs")
        access=read(ledger/(name+"-access.json"))
        packet=ROOT/"reviews/attachments"/label/"submission.pdf"
        if access["status"]!="PASS" or access["thread_id"]!=source["id"] or access["paper_sha256"]!=sha(packet):
            raise ValueError("Incomplete reader-access attestation")
        path=ROOT/output
        path.write_text(raw.rstrip("\n")+"\n")
        record={"reviewer":name,"thread":source["id"],"model":source["model"],"reasoning":source["reasoningEffort"],
                "pdf":sha(packet),"packet":label,"rating":"Weak Accept","confidence":4,"direct_first_read":True,
                "accepted":True,"review":output,"review_sha256":sha(path),"raw_final_text_sha256":hashlib.sha256(raw.encode()).hexdigest(),
                "access":str((ledger/(name+"-access.json")).relative_to(ROOT)),"recorded_utc":at}
        history.append(record)
    folder=ROOT/"evidence/resume-1204"
    (folder/"blind-decisions.json").write_text(json.dumps({"records":history},indent=2)+"\n")
    bundle=ROOT/"delivery/submission-f"
    package=read(bundle/"receipt.json")
    reviews=[d for d in history if d["pdf"]==package["pdf_sha256"]]
    if len(reviews)!=2 or len({d["thread"] for d in reviews})!=2 or any(d["reasoning"]!="max" or d["model"]!="gpt-6.2-astra" for d in reviews):
        raise ValueError("Fresh review acceptance criterion not met")
    first=read(ledger/"decision-d.json")
    if first["rating"]!="Accept" or first["direct_first_read"]:
        raise ValueError("Original iterative review outcome is inconsistent")
    result={"status":"PASS","paper_sha256":package["pdf_sha256"],"label":"submission-f","same_file_direct_accepts":len(reviews),
            "stage_one":{"rating":"Accept","confidence":4,"review":"reviews/round-one/submission-d-reassessment.md"},
            "direct_reviews":reviews,"source_zip_sha256":package["source_zip_sha256"],
            "verified_at_utc":datetime.now(timezone.utc).isoformat(),"external_submission":False}
    (bundle/"review-acceptance.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["same_file_direct_accepts"],result["paper_sha256"],flush=True)


if __name__=="__main__":main()
