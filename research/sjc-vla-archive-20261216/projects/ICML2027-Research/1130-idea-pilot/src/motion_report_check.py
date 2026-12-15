"""Verify the actual formal report in local Chromium and audit every local link."""

from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import unquote,urlsplit

import subprocess

TASK=Path(__file__).resolve().parents[1]
REPORT=TASK.parent/"doc/work-output/1130-idea-pilot/index.html"
OUT=TASK/"results/report-verification"


class Links(HTMLParser):
    def __init__(self):
        super().__init__();self.targets=[];self.ids=set()

    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if a.get("id"):
            if a["id"] in self.ids:raise ValueError(f"Repeated HTML id {a['id']}")
            self.ids.add(a["id"])
        if tag in ("a","img"):
            target=a.get("href" if tag=="a" else "src","")
            if not target:raise ValueError(f"Missing target for {tag}")
            self.targets.append(target)


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    p=Links();p.feed(REPORT.read_text())
    local=[];external=[]
    for ref in p.targets:
        url=urlsplit(ref)
        if url.scheme in ("https","http"):
            external.append(ref);continue
        path=(REPORT.parent/unquote(url.path)).resolve() if url.path else REPORT
        if not path.is_file() or not path.is_relative_to(TASK.parent):raise ValueError(f"Invalid local report target {ref}")
        if path==REPORT and url.fragment and url.fragment not in p.ids:raise ValueError(f"Invalid anchor {ref}")
        local.append(ref)
    node="/mnt/workspace/dlc-gpu-report/devtools/python/playwright/driver/node"
    result=subprocess.run([node,TASK/"src/report_browser.cjs",REPORT,OUT],capture_output=True,text=True)
    if result.returncode:raise RuntimeError(result.stderr[-4500:])
    browser=json.loads(result.stdout)
    receipt={"report_sha256":sha256(REPORT.read_bytes()).hexdigest(),"local_links":len(local),
             "external_citation_links":len(external),**browser}
    (OUT/"acceptance.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n")
    print(receipt)


if __name__=="__main__":run()
