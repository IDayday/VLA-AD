"""One-minute mechanical monitor for this independent extension only."""
from nv2_il_common import *

def main():
 seen=set();announced=set()
 while True:
  sources=[IL/'resources/SMOKE_SUBMISSION.json',IL/'resources/FORMAL_SUBMISSION.json',IL/'resources/TRAIN_SUBMISSION.json'];tasks=[]
  for p in sources:
   if p.exists():tasks.extend(read(p)['tasks'])
  ignored=read(IL/'resources/SUPERSEDED_TASKS.json').get('tasks',{}) if (IL/'resources/SUPERSEDED_TASKS.json').exists() else {};events=[]
  for task in sorted(set(tasks)-set(ignored)):
   result=POOL/'results'/(task+'.json');started=POOL/'claims'/task/'STARTED.json'
   if result.exists() and task not in seen:
    d=read(result);events.append(dict(task=task,status=d['status'],log=d.get('log')));seen.add(task)
    if d['status']=='FAILED':print('IL_TASK_FAILED',json.dumps(events,ensure_ascii=False),flush=True);return
   elif started.exists() and task not in announced and (datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(read(started)['time'])).total_seconds()>300:events.append(dict(task=task,status='FIVE_MINUTE_STAGE_CHECK_DUE'));announced.add(task)
  if events:print('IL_EVENTS',json.dumps(events,ensure_ascii=False),flush=True)
  atomic(IL/'resources/WATCH_CURRENT.json',dict(time=stamp(),seen=sorted(seen),tasks=sorted(set(tasks)-set(ignored))))
  if (IL/'CLOSEOUT.json').exists():print('IL_ALL_REQUESTED_EVALUATION_AND_REPORT_COMPLETE',flush=True);return
  time.sleep(60)

if __name__=='__main__':main()
