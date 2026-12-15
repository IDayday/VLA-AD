"""Mechanical one-minute monitor, restricted to this batch's immutable submissions."""
from b13_common import *
def main():
 previous=ROOT/'resources/WATCH_CURRENT.json';seen=set(read(previous).get('seen',[])) if previous.exists() else set();checked=set(read(previous).get('checked',[])) if previous.exists() else set()
 while True:
  tasks=[]
  for p in sorted((ROOT/'resources/submissions').glob('*.json')):tasks.extend(read(p)['tasks'])
  held=set()
  for holdfile in [ROOT/'resources/MAINLINE_PRIORITY_RESTORE.json',ROOT/'resources/SCORER_PACKING.json',ROOT/'resources/ENGINEERING_REPLACEMENTS.json']:
   if holdfile.exists():
    for row in read(holdfile).get('held_tasks',[]):
     owner=POOL/'claims'/row['task']/'OWNER.json'
     if owner.exists() and read(owner).get('status') in ['B13_MAINLINE_PRIORITY_HOLD','B13_SCORER_PACK_HOLD','B13_SUPERSEDED_ENGINEERING_HOLD']:held.add(row['task'])
  migration=ROOT/'resources/submissions/r127_two_admitted_nodes_rebalance.json'
  if migration.exists():
   for row in read(migration).get('rows',[]):
    owner=POOL/'claims'/row['old']/'OWNER.json'
    if owner.exists():
     record=read(owner)
     if record.get('status')=='B13_AUTHORIZED_SECOND_NODE_MIGRATION_HOLD' and record.get('replacement')==row['new']:
      held.add(row['old'])
  events=[];failed=False
  # Read only the six authorized resident heartbeats. Wake the researcher;
  # never restart residents, alter registration, or reschedule work here.
  allowed=read(W/'1102-single_front_repair_advancement_batch12/resources/POOL_EFFECTIVE.json')['allowed_pods'];now=datetime.datetime.now(datetime.timezone.utc)
  for pod in allowed:
   heartbeat=POOL/'nodes'/pod/'LIVE.json'
   if not heartbeat.exists():events.append(dict(task='NODE_HEALTH',pod=pod,status='MISSING_AUTHORIZED_RESIDENT_HEARTBEAT'));failed=True;continue
   state=read(heartbeat);age=(now-datetime.datetime.fromisoformat(state['time'])).total_seconds()
   if age>600 or state.get('status')=='FAILED':events.append(dict(task='NODE_HEALTH',pod=pod,status='STALE_OR_FAILED_AUTHORIZED_RESIDENT',heartbeat_age_seconds=age,current_task=state.get('task')));failed=True
  for task in sorted(set(tasks)):
   result=POOL/'results'/(task+'.json');started=POOL/'claims'/task/'STARTED.json'
   if result.exists() and task not in seen:
    d=read(result);seen.add(task);events.append(dict(task=task,status=d['status'],log=d.get('log')))
    if d['status']=='FAILED':failed=True
   elif not result.exists() and started.exists() and task not in checked and (datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(read(started)['time'])).total_seconds()>300:
    checked.add(task);events.append(dict(task=task,status='FIVE_MINUTE_SEMANTIC_CHECK_DUE'))
  if events:print('B13_EVENTS',json.dumps(events),flush=True)
  atomic(ROOT/'resources/WATCH_CURRENT.json',dict(time=stamp(),pid=os.getpid(),script=str(Path(__file__).resolve()),tasks=sorted(set(tasks)),seen=sorted(seen),checked=sorted(checked),held=sorted(held)))
  if failed:print('B13_FAILURE',json.dumps(events),flush=True);return
  if tasks and set(tasks)<=seen|held:print('B13_CURRENT_SUBMISSION_WAVE_COMPLETE_WITH_DOCUMENTED_HOLDS',flush=True);return
  time.sleep(60)
if __name__=='__main__':main()
