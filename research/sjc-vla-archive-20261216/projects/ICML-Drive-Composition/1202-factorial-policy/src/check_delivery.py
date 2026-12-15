"""Check local report links, frozen paper identity, and transparent internal review records."""
import argparse,hashlib,json,re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote,urlsplit
root=Path(__file__).resolve().parents[1]
report=root.parent/"doc/work-output"/root.name/"index.html"

class Resources(HTMLParser):
    def __init__(self):
        super().__init__();self.links=[];self.ids=set()
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if attrs.get("id"):self.ids.add(attrs["id"])
        for k in ("src","href"):
            if k in attrs:self.links.append(attrs[k])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument("--final",action="store_true");a=p.parse_args()
    html=Resources();html.feed(report.read_text())
    for link in html.links:
        u=urlsplit(link)
        if u.scheme or u.netloc:continue
        path=(report.parent/unquote(u.path)).resolve() if u.path else report
        if not path.exists():raise FileNotFoundError(path)
        if path==report and u.fragment and u.fragment not in html.ids:raise ValueError(link)
    for f in ["results/analysis-main/summary.json","results/partial-id-v2.json","results/replay-check/acceptance.json",
              "results/projection/clock-v2-navhard/acceptance.json","logs/hug/h81-a1/acceptance.json",
              "delivery/replication/qwen-navtest-pairs.json","logs/infra/preflight.json"]:
        if not (root/f).is_file():raise FileNotFoundError(f)
    data=root/'delivery/replication/qwen-navtest-pairs.npz'
    assert sha(data)==json.loads(data.with_suffix('.json').read_text())['filesha256']
    result={'mode':'final' if a.final else 'interim','local_links':len(html.links),'verified_pairs_npz':sha(data)}
    camera=root/"delivery/replication/recog-camera-navtest-pairs.npz"
    assert sha(camera)==json.loads(camera.with_suffix(".json").read_bytes())["filesha256"]
    result["verified_camera_pairs_npz"]=sha(camera)
    calib=root/"delivery/replication/calibration-speeds.npz"
    assert sha(calib)==json.loads((calib.parent/"calibration.json").read_bytes())["sha256"]
    if a.final:
        science=json.loads((root/"results/hug/closed-loop-evidence.json").read_bytes())
        assert science["complete"] and science["verified_episodes"]==science["registered_episodes"]
        result["verified_hug_episodes"]=science["verified_episodes"]
        replication=json.loads((root/"delivery/replication-verification.json").read_bytes())
        assert replication["status"]=="accepted" and replication["reported_episodes"]==science["verified_episodes"]
        result["reproduced_score_tables"]=len(replication["reaggregated_scores"])
        pdf=root/'delivery/manuscript.pdf'
        digest=sha(pdf)
        reviews=json.loads((root/'review/ledger.json').read_text())
        if not reviews or reviews[0]["stage"]!="initial":
            raise ValueError("Initial manuscript reading missing")
        pending=None
        streak=[]
        previous={}
        for r in reviews:
            assert r["model"]=="gpt-6.2-astra" and r["effort"]=="max" and r["fork_turns"]=="none"
            record=root/r["record"]
            assert record.is_file() and sha(record)==r["review_sha256"]
            packet=root/"review/packets"/r["manuscript_sha256"][:16]/"submission.pdf"
            assert packet.is_file() and sha(packet)==r["manuscript_sha256"]
            if r["first_read"]!=(r["agent"] not in previous):
                raise ValueError("Incorrect first-reading status")
            if pending and (r["stage"]!="rereview" or r["agent"]!=pending):
                raise ValueError("Prior reader's rejection requires its own rereview")
            if r["stage"]=="rereview" and (not pending or r["manuscript_sha256"]==previous[r["agent"]]):
                raise ValueError("Rereview must evaluate a revised manuscript")
            if r["stage"]=="direct" and not r["first_read"]:
                raise ValueError("A direct reader lacks independence")
            if not 1<=r["overall"]<=6:
                raise ValueError("Rating outside six-point scale")
            previous[r["agent"]]=r["manuscript_sha256"]
            if r["overall"]<4:
                pending=r["agent"]
                streak=[]
            elif r["stage"]=="direct":
                if streak and r["manuscript_sha256"]!=streak[-1]["manuscript_sha256"]:
                    streak=[]
                streak.append(r)
            else:
                pending=None
                streak=[]
        if pending or len(streak)<2 or streak[-1]["manuscript_sha256"]!=digest:
            raise ValueError("Two independent positive first readings on the final version are outstanding")
        package=json.loads((root/"delivery/package.json").read_text())
        assert package["paper_sha256"]==digest and sha(root/"delivery"/package["file"])==package["sha256"]
        result.update(pdf_sha256=digest,direct_agents=[r["agent"] for r in streak[-2:]],reviews=len(reviews))
    f=root/'delivery'/('verified-final.json' if a.final else 'verified-interim.json')
    f.write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()
