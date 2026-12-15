"""Verify the frozen report, actual quota event, two scientific queue additions and author-facing navigation."""
from datetime import datetime,timezone
from pathlib import Path
import os

from dec04_delivery_check import verify_page
from dec04_node import NODE,OUT,POOL,ROOT
from pack_labels import atomic_json
from residual_panel import read,sha


def main():
    event=read(OUT/"quota-at-boundary.json")
    if event["threshold_percent"]!=45 or event["remaining_percent"]>45:raise ValueError("Wrong stage trigger")
    stamp=datetime.fromisoformat(event["reported_at_beijing"]).astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    delivery=ROOT/"delivery"/("quota-"+stamp)
    data=read(delivery/"manifest.json");close=read(delivery/"quota-monitor-end.json")
    html=ROOT.parent/data["frozen_report"];web=verify_page(html)
    if (data["quota_boundary"]!=event or data["node"]!=NODE or web["sha256"]!=data["research_report_sha256"]
            or data["review_passes"]!=2 or close["inclusive_event"]!=event):
        raise ValueError("Frozen manifest, ACL or quota receipt differs")
    if sha(ROOT/"delivery"/data["paper_edition"]/"manuscript.pdf")!=data["pdf_sha256"]:
        raise ValueError("Unmatched final paper")
    plans=read(OUT/"recovery-issued-deadline-full/QUEUE-VERIFIED.json")
    if plans["node"]!=NODE or plans["boundary"]!=event or len(plans["specs"])!=4:
        raise ValueError("Deadline experiment did not enter the assigned queue")
    count=0
    for key,expected in plans["specs"].items():
        path=POOL/"pools/main/tasks"/(key+".json")
        if sha(path)!=expected:raise ValueError("Changed deadline queue receipt")
        count+=1
    trials=data["hug_streaming"]["repeat_queue"]
    if len(trials)!=2 or {r["gpus"] for r in trials}!={0,16}:
        raise ValueError("HUGSIM matched repeat and independent scoring not both registered")
    for t in trials:
        if sha(POOL/"pools/main/tasks"/(t["id"]+".json"))!=t["spec_sha256"]:raise ValueError("Changed repeat receipt")
    links={"archive":str(html.relative_to(ROOT.parent)),"handoff":str((delivery/"README.md").relative_to(ROOT.parent))}
    nav=ROOT.parent/"研究导航.md";note=" · [本轮额度触发交接]("+links["handoff"]+") · [触发时封存报告]("+links["archive"]+")"
    lines=nav.read_text().splitlines()
    if note not in "\n".join(lines):
        hits=[i for i,s in enumerate(lines) if s.startswith("| 2026-12-03 至 12-04 |") and "1202-vla-action-head/PLAN.md" in s]
        if len(hits)!=1:raise ValueError("Could not identify historical research row")
        i=hits[0];lines[i]=lines[i].rstrip().removesuffix("|").rstrip()+note+" |"
        nav.write_text("\n".join(lines)+"\n")
    log=ROOT/"WORK_LOG.md";marker="## 阶段性交付 "+stamp
    if marker not in log.read_text():
        relative=os.path.relpath(delivery/"README.md",ROOT)
        with log.open("a") as f:f.write("\n"+marker+"\n\n北京时间 "+event["reported_at_beijing"][:19].replace("T"," ")+
          f' 周额度达到 {event["remaining_percent"]}%。归档 {data["paper_edition"]}，两项主指标和两名同稿独立首读已核对。'
          f'另有四步开发全量真实时限队列和两步 HUGSIM 同设备复测队列在授权节点接续。[封存交付]({relative})。\n')
    receipt={"status":"PASS","node":NODE,"event":event,"report":web,"paper_sha256":data["pdf_sha256"],
             "frozen_reviewers":data["review_passes"],"deadline_tasks":count,"repeat_tasks":len(trials),
             "science_fingerprints":len(data["sha256"]),"navigation":links,"monitor_closed":close["result"]}
    atomic_json(delivery/"final-verification.json",receipt)
    print(delivery,receipt,flush=True)


if __name__=="__main__":main()
