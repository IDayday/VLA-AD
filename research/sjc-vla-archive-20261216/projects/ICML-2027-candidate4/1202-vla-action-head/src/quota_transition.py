"""Apply the user's Beijing-time branches to the team's read-only quota watcher."""
import argparse
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import subprocess
import sys
import time

WATCHER=Path("/mnt/workspace/codex-quota-monitor/watch.py")
RECORDS=Path(__file__).resolve().parents[1]/"records"
CUTOFF=datetime(2026,12,3,14,tzinfo=timezone(timedelta(hours=8)))

def decision(phase,event):
    kind=event["event"]
    if kind not in ("below_threshold","quota_increased"):
        return "check_monitor",phase
    if phase==15:
        if kind=="quota_increased":return "resume_monitor",60
        at=datetime.fromisoformat(event["reported_at_beijing"])
        if at>=CUTOFF:return "resume_monitor",5
        return "wind_down",15
    if phase==5 or kind=="below_threshold":return "wind_down",phase
    return "resume_monitor",60

def state(status,threshold,event=None):
    payload=dict(status=status,active_threshold=threshold,utc=datetime.now(timezone.utc).isoformat(),event=event)
    path=RECORDS/"quota-control-state.json";temp=path.with_suffix(".pending")
    temp.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n");temp.replace(path)
    return payload

def supervise():
    # The first public watcher already runs under an exec tool session. A second quota query is unnecessary.
    initial=RECORDS/"quota-watch-15.jsonl";state("monitoring",15)
    while not initial.exists() or not initial.read_text().strip():time.sleep(2)
    phase=15;event=json.loads(initial.read_text().splitlines()[-1])
    while True:
        action,next_phase=decision(phase,event)
        (RECORDS/"quota-transitions.jsonl").open("a").close()
        with (RECORDS/"quota-transitions.jsonl").open("a") as out:
            out.write(json.dumps(dict(phase=phase,action=action,next_threshold=next_phase,event=event),ensure_ascii=False)+"\n")
        if action!="resume_monitor":
            print(json.dumps(state(action,phase,event),ensure_ascii=False),flush=True)
            return 0 if action=="wind_down" else 3
        phase=next_phase;state("monitoring",phase,event)
        run=subprocess.run([sys.executable,"-B",str(WATCHER),"--threshold",str(phase)],text=True,stdout=subprocess.PIPE)
        lines=run.stdout.strip().splitlines()
        if not lines:
            print(json.dumps(state("check_monitor",phase,{"event":"missing_event","returncode":run.returncode}),ensure_ascii=False),flush=True);return 3
        event=json.loads(lines[-1])
        with (RECORDS/f"quota-watch-{phase}.jsonl").open("a") as out:out.write(json.dumps(event,ensure_ascii=False)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--check",action="store_true");a=p.parse_args()
    if a.check:
        def ev(k,at):return {"event":k,"reported_at_beijing":at}
        before="2026-12-03T13:59:59+08:00";at="2026-12-03T14:00:00+08:00"
        assert decision(15,ev("below_threshold",before))==("wind_down",15)
        assert decision(15,ev("below_threshold",at))==("resume_monitor",5)
        assert decision(15,ev("quota_increased",before))==("resume_monitor",60)
        assert all(decision(5,ev(k,at))==("wind_down",5) for k in ("below_threshold","quota_increased"))
        assert decision(60,ev("quota_increased",at))==("resume_monitor",60) and decision(60,ev("below_threshold",at))==("wind_down",60)
        assert decision(15,ev("query_failed",at))==("check_monitor",15)
        print("All threshold branches match the Beijing-time contract.")
    else:sys.exit(supervise())
