"""Verify the stated two-main-metric and two-direct-review acceptance on the same manuscript."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

TASK=Path(__file__).resolve().parents[1]
DELIVERY=TASK/"delivery/two-primary-reviewed"


def read(p):return json.loads(p.read_bytes())


def sha(p):
    with p.open("rb") as s:return hashlib.file_digest(s,"sha256").hexdigest()


def check_review(slot,review,common_sha):
    r=read(TASK/review["capture"]);e=read(TASK/review["review"]);state=r["effective_thread"]
    if (r["synthetic"] or not r["eligible"] or r["pdf_sha256"]!=common_sha or r["slot"]!=slot
            or state["model"]!="gpt-6.2-astra" or state["reasoningEffort"]!="max" or state["runtimeWorkspaceRoots"]
            or state["instructionSources"] or state["sandbox"]["networkAccess"] or state["sandbox"]["type"]!="readOnly"
            or state["activePermissionProfile"]["id"]!="packet" or r["review_sha256"]!=sha(TASK/review["review"])
            or e["unreadable_pages"] or e["recommendation"] not in {"Weak Accept","Accept","Strong Accept"}):
        raise ValueError(f"Unverified paper-only review {slot}")
    if slot.startswith("blind") and (not r["fresh_first_read"] or r["history_before"] or r["history_turn_ids"]!=[r["turn_id"]]):raise ValueError("Reused reviewer history")
    if r["audit"].get("observed_allowed_tools"):
        for c in r["audit"]["observed_allowed_tools"]:
            if not (c["tool"].endswith("view_image") and c.get("page_sha256")):raise ValueError("Non-paper reviewer tool")
    return {"slot":slot,"recommendation":e["recommendation"],"model":state["model"],"effort":state["reasoningEffort"],
            "fresh_first_read":r["fresh_first_read"],"thread":r["thread_id"],"turn":r["turn_id"],"receipt":review["capture"]}


def validate():
    paper=DELIVERY/"manuscript.pdf";manuscript=sha(paper)
    reviewed=read(DELIVERY/"acceptance.json");source=read(DELIVERY/"source-verification.json")
    if (reviewed["manuscript_sha256"]!=manuscript or source["pdf_sha256"]!=manuscript or sha(DELIVERY/"manuscript-source.zip")!=source["source_zip_sha256"]
            or not source["pages"]==source["raster_identical_pages_96dpi"]==source["selectable_text_identical_pages"]==27):raise ValueError("Peer-reviewed manuscript and rebuild differ")
    direct=read(TASK/reviewed["blind_receipt"])
    if not direct["passed"] or direct["synthetic"] or direct["pdf_sha256"]!=manuscript or set(direct["reviews"])!={"blind-a","blind-b"}:raise ValueError("Missing same-PDF direct reviews")
    reviews=[check_review(k,v,manuscript) for k,v in reviewed["verdicts"].items()]
    if len({r["thread"] for r in reviews})!=3:raise ValueError("Reviewers are not distinct")
    study=TASK/"runtime/edge-full-support";freeze=read(study/"design/freeze.json")
    model="native-soft-mix-271011";weight=freeze["weights"][model];head=TASK/"delivery/edge-g2-actual-action"
    modelinfo=read(head/"manifest.json")
    if (freeze["seed"]!=271011 or freeze["method"]!="native-soft-mix" or sha(head/"weights.pt")!=weight
            or sha(study/"trained"/model/"weights.pt")!=weight or modelinfo["checkpoint_sha256"]!=weight
            or any(sha(head/k)!=digest for k,digest in modelinfo["files"].items())):raise ValueError("Paper primary differs from the portable checkpoint")
    submission=study/"evaluation/TEST";ex=read(submission/"exports.json");forecast=sha(submission/(model+".json"))
    if forecast!=ex["predictions"][model] or ex["selection"]!=sha(study/"design/freeze.json") or ex["weights"][model]!=weight:raise ValueError("Forecast does not come from the registered policy")
    scores={}
    for version,minimum in (("v1",93.),("v2",90.7)):
        folder=submission/("official-"+version)
        proof=read(submission/(version+"-verified.json"));result=read(folder/"complete.json")
        arm=result["models"][model];value=arm["value"]
        if (proof["native_receipt"]!=sha(folder/"complete.json") or proof["primary_checkpoints"]["271011"]!=weight
                or not result["full_split_covered"] or result["scenes"]!=12146 or result["protocol"]!=version or result["split"]!="TEST"
                or result["predictions"][model]["sha256"]!=forecast or value<minimum or sha(folder/model/"per-scene.csv.gz")!=arm["files_sha256"]["per-scene.csv.gz"]):
            raise ValueError(f"Unverified primary metric {version}")
        scores[version]={"value":value,"required":minimum,"scenes":result["scenes"],"source":str((folder/"complete.json").relative_to(TASK))}
        if version=="v2":
            n=arm["metric_counts"]["two_frame_extended_comfort"]
            if n<=0:raise ValueError("Primary v2 did not evaluate cross-frame comfort")
            scores[version]["valid_two_frame_extended_comfort_rows"]=n
    dest=TASK/"results/acceptance-dec4";dest.mkdir(parents=True,exist_ok=True)
    doc={"scientific_acceptance":"two_registered_primary_metrics_and_two_independent_direct_reads_verified",
         "verified_at_utc":datetime.now(timezone.utc).isoformat(),"frozen_model":model,"checkpoint_sha256":weight,"same_submitted_actions_sha256":forecast,
         "manuscript_sha256":manuscript,"scores":scores,"reviewers":reviews,"paper":str(paper.relative_to(TASK)),"portable_head":str(head.relative_to(TASK)),
         "scope":"Numeric SOTA uses the commissioning thresholds. Post-freeze results are independently dated in the supplementary research report."}
    temp=dest/".complete.pending";temp.write_text(json.dumps(doc,indent=2,ensure_ascii=False)+"\n");temp.replace(dest/"complete.json");print(doc["scientific_acceptance"],scores["v2"])


if __name__=="__main__":validate()
