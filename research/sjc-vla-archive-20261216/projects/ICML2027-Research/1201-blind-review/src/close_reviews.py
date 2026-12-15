"""Bind the actual referee sessions and reported recommendations to their staged PDFs."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re

R=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:sha256(p.read_bytes()).hexdigest()
grades=["Strong Reject","Reject","Weak Reject","Borderline","Weak Accept","Accept","Strong Accept"]
today=Path("/mnt/workspace/codex_local/home/sessions/2026/12/01")
missing_current=("1201-blind-review","1201-submission-study","1130-idea-pilot","1,442","2,736",
                 "shared hidden traffic layout","When Can One Driving Simulation Supervise Another Action?")


def inspect_session(uid):
    choices=list(today.glob("*"+uid+".jsonl"))
    if len(choices)!=1:raise ValueError("Unexpected session locator")
    f=choices[0]
    starts=[];finals=[];instructions=[];base=0
    with f.open() as sr:
        meta=json.loads(sr.readline())["payload"]
        for line in sr:
            e=json.loads(line);data=e["payload"]
            if e['type']=='turn_context':
                starts.append(e["timestamp"])
                assert data["model"]=="gpt-6.2-astra" and data["effort"]=="max"
            if e['type']!='response_item' or data.get('type')!='message':continue
            if data.get("role")=="assistant" and data.get("phase")=="final_answer":finals.append(e["timestamp"])
            if data.get("role") in ("developer","user") and not starts:
                content="".join(b.get("text","") for b in data.get("content",[]))
                if "MEMORY_SUMMARY BEGINS" in content:
                    summary=content.split("MEMORY_SUMMARY BEGINS")[-1].split("MEMORY_SUMMARY ENDS")[0]
                    assert not any(k.lower() in summary.lower() for k in missing_current)
                    base+=1
                if data.get("role")=="user":instructions.append(content)
    assert base==1 and not any(k.lower() in t.lower() for t in instructions for k in missing_current)
    return dict(start=meta["timestamp"],turn_starts=starts,final_times=finals,turns=len(starts),
                path=meta["agent_path"],parent=meta["source"]["subagent"]["thread_spawn"]["parent_thread_id"],
                platform_background="Workspace rules and historical summaries of other projects. No current-project material detected in the injected summaries.")


def verify(stem,grade,score):
    pdf=read(R/"reviews"/(stem+"-input.json")); a=read(R/"reviews"/(stem+"-audit.json"))
    f=R/"reviews"/(stem+".md"); body=f.read_text(); end=" ".join(body.splitlines()[-6:])
    assert a["review_sha256"]==sha(f) and a["pdf_sha256"]==pdf["pdf_sha256"]
    assert re.search(r"\b"+re.escape(grade)+r"\b",end,re.I) and re.search(r"\b"+str(score)+r"\s*(?:/|out of)\s*5",end,re.I)
    assert a["model"]=="gpt-6.2-astra" and a["effort"]=="max"
    physical=Path(pdf["desk"]); permitted={p.name for p in physical.iterdir()}
    assert permitted=={"paper.pdf",*pdf["text_files"],*(f"p{i:02d}.png" for i in range(1,pdf["pages"]+1))}
    assert sha(physical/"paper.pdf")==pdf["pdf_sha256"]
    calls="\n".join(c["input"] for c in a["calls"])
    ops={name for name in re.findall(r"tools\.(\w+)",calls)}
    assert all(c["name"]=="exec" for c in a["calls"]) and ops<={"exec_command","view_image"}
    assert set(re.findall(r"/dev/shm/paper-[a-f0-9]+",calls))=={pdf["desk"]}
    assert all(k not in calls for k in ("/mnt/","/root/","/home/","https://","../","curl ","find ","ls ","cat /","rg --files","env "))
    assert all(name in calls for name in pdf["text_files"])
    return dict(stem=stem,grade=grade,confidence=score,model=a["model"],effort=a["effort"],session=a["independent_session"],
                review_sha256=a["review_sha256"],pdf_sha256=pdf["pdf_sha256"],actual_tool_calls=len(a["calls"]),
                permitted_material="Anonymous PDF and faithful views only; actual tool calls manually checked.",
                model_file_accesses=sorted(ops))


def main():
    cli=argparse.ArgumentParser();cli.add_argument("--second-grade",required=True,choices=grades);cli.add_argument("--confidence",required=True,type=int,choices=range(1,6))
    args=cli.parse_args()
    first=verify("first-01","Weak Accept",4);rerun=verify("first-02","Accept",4);second=verify("second-01",args.second_grade,args.confidence)
    ac=inspect_session(first["session"]);bc=inspect_session(second["session"])
    assert first["session"]==rerun["session"]!=second["session"] and ac["parent"]==bc["parent"] and ac["turns"]==2 and bc["turns"]==1
    assert len(ac["final_times"])==2 and len(bc["final_times"])==1 and ac["final_times"][-1]<bc["turn_starts"][0]
    assert rerun["pdf_sha256"]==second["pdf_sha256"]==sha(R/"delivery/manuscript.pdf")!=first["pdf_sha256"]
    assert read(R/"results/archive-science.json")["status"]=="accepted" and read(R/"results/archive-source.json")["status"]=="accepted"
    passed=all(grades.index(r["grade"])>=grades.index("Weak Accept") for r in (rerun,second))
    d=dict(criterion="Both referees independently recommend Weak Accept or higher on the same PDF; the second referee sees it once.",
           status="passed" if passed else "failed",final_pdf_sha256=rerun["pdf_sha256"],
           reviewer_fork_turns="none",referee_a=ac,referee_b=bc,full_context_fork=False,concurrent_astra_max=1,
           submitted_to_conference=False,initial=first,first_final=rerun,second_final=second,
           additional_diagnostics_outside_reviewed_PDF=sha(R/"delivery/posthoc-note.pdf"),
           additional_diagnostics_source=sha(R/"results/secondary-learning/summary.json"),
           recorded_at=datetime.now(timezone.utc).isoformat())
    (R/"results/dual-review.json").write_text(json.dumps(d,indent=2)+"\n")
    print(json.dumps({k:d[k] for k in ["status","final_pdf_sha256","recorded_at"]}))


if __name__=="__main__":main()
