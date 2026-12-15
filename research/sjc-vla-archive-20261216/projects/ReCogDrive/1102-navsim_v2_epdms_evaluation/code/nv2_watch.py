from nv2_common import *
def main():
 seen=set();announced=set();stale_seen=set()
 ack=ROOT/'resources/WATCH_ACK.json'
 if ack.exists():seen=set(read(ack)['seen'])
 while True:
  tasks=[p.stem for p in (ROOT/'resources/tasks').glob('*.json')];events=[]
  for task in tasks:
   p=POOL/'results'/(task+'.json')
   if p.exists() and task not in seen:
    d=read(p);events.append(dict(task=task,status=d['status'],log=d.get('log')));seen.add(task)
   if p.exists():continue
   spec=read(ROOT/'resources/tasks'/(task+'.json'));args=spec.get('arguments',[]);live=None
   if '--live' in args:live=Path(args[args.index('--live')+1])
   elif '--population' in args and '--shard' in args:
    pop=args[args.index('--population')+1];shard=int(args[args.index('--shard')+1]);scope=args[args.index('--scope')+1] if '--scope' in args else 'formal'
    if Path(spec['script']).name=='nv2_score.py':live=ROOT/f'workers/{pop}/{scope}/shard{shard:03d}/LIVE.json'
   if live is not None and live.exists() and (POOL/'claims'/task/'STARTED.json').exists():
    try:
     age=time.time()-live.stat().st_mtime;key=(task,live.stat().st_mtime_ns)
     started_age=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(read(POOL/'claims'/task/'STARTED.json')['time'])).total_seconds()
     if age>600 and started_age>600 and key not in stale_seen:events.append(dict(task=task,status='SCORING_PROGRESS_STALLED_10MIN',live=str(live),last=read(live)));stale_seen.add(key)
    except OSError:pass
   started=POOL/'claims'/task/'STARTED.json'
   if started.exists() and task not in seen and task not in announced:
    d=read(started);age=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(d['time'])).total_seconds()
    if age>=300:events.append(dict(task=task,status='FIVE_MINUTE_SEMANTIC_CHECK_DUE'));announced.add(task)
  atomic(ack,dict(time=stamp(),seen=sorted(seen),five_minute_announced=sorted(announced),pending=len(set(tasks)-seen)))
  if events:print(json.dumps(dict(time=stamp(),count=len(events),events=events[:8]),ensure_ascii=False),flush=True)
  time.sleep(60)
if __name__=='__main__':main()
