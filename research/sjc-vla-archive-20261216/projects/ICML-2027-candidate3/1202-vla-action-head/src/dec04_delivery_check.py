"""Check the report's local evidence links, review PDF and headline benchmark figures."""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote,urlsplit
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from dec04_current_edition import current


class Contents(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs=[];self.anchors=set();self.duplicates=[]

    def handle_starttag(self,tag,attrs):
        data=dict(attrs)
        if (anchor:=data.get("id")):
            if anchor in self.anchors:self.duplicates.append(anchor)
            self.anchors.add(anchor)
        if tag in ("a","img"):
            key="href" if tag=="a" else "src"
            if data.get(key):self.refs.append(data[key])


def verify_page(path):
    info=Contents();info.feed(path.read_text())
    if info.duplicates:raise ValueError(f"Duplicate section anchors: {info.duplicates}")
    local=0
    for target in info.refs:
        parsed=urlsplit(target)
        if parsed.scheme or parsed.netloc:continue
        filename=unquote(parsed.path)
        dest=(path.parent/filename).resolve() if filename else path
        if not dest.exists():raise ValueError(f"Unresolved reference {target}")
        if parsed.fragment and dest==path and unquote(parsed.fragment) not in info.anchors:
            raise ValueError(f"Unresolved page anchor {target}")
        local+=1
    return {"local_links_and_images":local,"section_anchors":len(info.anchors),"sha256":sha(path)}


def main():
    folder=ROOT/"evidence/resume-1204"
    report=ROOT.parent/"doc/work-output/1202-vla-action-head/index.html"
    delivery,v,acceptance=current()
    doc=delivery/"manuscript.pdf"
    if v["pdf"]!=sha(doc) or v["last_main_body_page"]>8:raise ValueError("Manuscript differs from the format check")
    scores=read(ROOT/"results/benchmark-scoreboard/all-benchmarks.json")["benchmarks"]
    a=read(folder/"stream-agent/TEST/opened.json")["results"]["v2.2"]["score"]
    b=read(folder/"stream-agent/NAVHARD/opened.json")["results"]["v2.2"]["score"]
    m=read(folder/"augmented-api/full/opened.json")["score"]
    if not (a*100>=90.7 and b*100>=45 and m*100>=45):
        raise ValueError("Claimed results no longer cross the prespecified thresholds")
    if scores["AlpaSim scene score"]["passes"] or scores["HUGSIM HD-Score"]["passes"]:
        raise ValueError("The historical transfer policies were erroneously labeled as successful")
    snapshot=read(folder/"report-version.json")
    if snapshot["sha256"]!=sha(report) or snapshot["paper"]!=v["pdf"]:
        raise ValueError("Report and manuscript current heads differ")
    archive=report.parent/"archive-20261203.html"
    if (acceptance["status"]!="PASS" or acceptance["same_file_direct_accepts"]!=2 or
            sha(delivery/"manuscript.pdf")!=v["pdf"] or acceptance["paper_sha256"]!=v["pdf"] or
            sha(delivery/"latex-source.zip")!=acceptance["source_zip_sha256"]):
        raise ValueError("The delivered PDF, its sources or the direct-review count changed")
    identities=set()
    for r in acceptance["direct_reviews"]:
        access=read(ROOT/r["access"])
        if (sha(ROOT/r["review"])!=r["review_sha256"] or r["pdf"]!=v["pdf"] or
                not r["accepted"] or not r["direct_first_read"] or r["reasoning"]!="max" or
                r["model"]!="gpt-6.2-astra" or access["status"]!="PASS" or
                access["forked_from"] is not None or access["thread_id"]!=r["thread"]):
            raise ValueError("Direct-review evidence or context separation changed")
        identities.add(r["thread"])
    if len(identities)!=2:
        raise ValueError("Independent direct reviews require distinct threads")
    data={"status":"PASS","current":verify_page(report),"archive":verify_page(archive),
          "paper":{"sha256":v["pdf"],"label":delivery.name,"pages":v["pages"],"main_pages":v["last_main_body_page"]},
          "online_single_request":{"navtest_epdms":100*a,"navhard_epdms":100*b},
          "independent_augmented_navhard":100*m,"same_file_direct_first_reads":len(identities),
          "review_receipt":sha(delivery/"review-acceptance.json"),"scoreboard":sha(ROOT/"results/benchmark-scoreboard/all-benchmarks.json")}
    atomic_json(folder/"delivery-check.json",data)
    print(data["current"],data["paper"],flush=True)


if __name__=="__main__":main()
