"""Record the signed-in quota watcher's public event and apply the owner's phase rules."""
from datetime import datetime,timedelta,timezone
from pathlib import Path
import argparse
import json
import os
import sys

ROOT=Path(__file__).resolve().parents[1]/'evidence/quota-monitor'
CUTOFF=datetime(2026,12,3,14,0,tzinfo=timezone(timedelta(hours=8)))


def transition(threshold,event,stamp):
    if event=='below_threshold':
        if threshold==15 and stamp>=CUTOFF:return 'restart',5
        return 'wind_down',threshold
    if event=='quota_increased':
        if threshold==5:return 'wind_down',5
        return 'restart',60
    if event in ('query_failed','account_changed'):return 'diagnose',threshold
    return 'diagnose',threshold


def write(path,data):
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    os.replace(tmp,path)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=('start','event','check'))
    p.add_argument('--threshold',type=int,choices=(5,15,60),default=15)
    p.add_argument('--session',type=int)
    args=p.parse_args()
    if args.command=='check':
        before=CUTOFF-timedelta(seconds=1)
        assert transition(15,'below_threshold',before)==('wind_down',15)
        assert transition(15,'below_threshold',CUTOFF)==('restart',5)
        assert transition(15,'quota_increased',before)==('restart',60)
        assert transition(5,'quota_increased',before)==('wind_down',5)
        assert transition(60,'quota_increased',before)==('restart',60)
        assert transition(60,'below_threshold',before)==('wind_down',60)
        return
    ROOT.mkdir(parents=True,exist_ok=True)
    if args.command=='start':
        write(ROOT/'state.json',{'state':'watching','threshold':args.threshold,'tool_session':args.session,
                  'started_utc':datetime.now(timezone.utc).isoformat(),'cutoff_beijing':CUTOFF.isoformat()})
        return
    event=json.load(sys.stdin)
    stamp=datetime.fromisoformat(event['reported_at_utc'])
    action,next_threshold=transition(args.threshold,event['event'],stamp)
    safe={k:event[k] for k in ('event','message','reported_at_utc','reported_at_beijing',
          'weekly_remaining_percent','previous_weekly_remaining_percent','weekly_resets_at_utc',
          'previous_weekly_resets_at_utc','consecutive_errors','reason') if k in event}
    record={'threshold':args.threshold,'next_threshold':next_threshold,'state':action,'detail':safe}
    name=stamp.strftime('%Y%m%dT%H%M%SZ')+'-'+str(args.threshold)+'-'+event['event']
    write(ROOT/(name+'.json'),record)
    write(ROOT/'state.json',record)
    print(json.dumps(record,ensure_ascii=False))


if __name__=='__main__':main()
