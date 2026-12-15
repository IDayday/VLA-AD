"""Check the final distributed files, scientific receipts, review condition and cloud snapshot."""
from hashlib import sha256
import json
from pathlib import Path

R=Path(__file__).resolve().parents[1]
read=lambda s:json.loads((R/s).read_bytes())
digest=lambda p:sha256(p.read_bytes()).hexdigest()
report=R.parent/"doc/work-output/1201-blind-review/index.html"
review=read("results/dual-review.json");layout=read("tmp/report-view/layout.json")
man=read("delivery/manifest.json");cloud=read("logs/cloud-close/RESULT.json")
assert review["status"]=="passed" and not layout["errors"]
for fname,meta in man["artifacts"].items():
    assert digest(R/"delivery"/fname)==meta["sha256"]
assert digest(R/"delivery/posthoc-note.pdf")==man["subsequent_author_note"]["sha256"]
assert read("results/archive-science.json")["archive_sha256"]==man["artifacts"]["supplement.zip"]["sha256"]
assert read("results/archive-source.json")["source_sha256"]==man["artifacts"]["manuscript-source.zip"]["sha256"]
assert review["final_pdf_sha256"]==man["reviewed_manuscript_sha256"]
receipts={k:digest(R/"results"/p) for k,p in [("double_review","dual-review.json"),("source_rebuild","archive-source.json"),
                                            ("scientific_replay","archive-science.json"),("posthoc_replay","secondary-learning/ACCEPTED.json")]}
end=dict(status="accepted",task_condition=review["criterion"],first_final=review["first_final"]["grade"],
         second_final=review["second_final"]["grade"],second_referee_turns=review["referee_b"]["turns"],artifacts=man,
         html_sha256=digest(report),browser=layout,validation_digests=receipts,
         technical_clarifications_sha256=digest(R/"delivery/technical-clarifications.md"),
         cloud={v["job_id"]:v["status"] for v in cloud["jobs"]},cloud_checked_at_utc=cloud["checked_at_utc"],
         cloud_lifecycle_actions=0,submitted_to_conference=False)
(R/"results/final-acceptance.json").write_text(json.dumps(end,indent=2)+"\n")
print(end["status"],end["first_final"],end["second_final"],end["second_referee_turns"],end["cloud"])
