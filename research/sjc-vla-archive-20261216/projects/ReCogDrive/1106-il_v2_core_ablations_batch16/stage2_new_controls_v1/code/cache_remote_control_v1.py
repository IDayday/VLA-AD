"""Task-scoped read-only snapshots or guarded recovery of a childless CPU parent."""
from pathlib import Path
import argparse,concurrent.futures,json,re,shlex,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];Q=Path('/mnt/workspace/compute-pool/pools/main')
sys.path.insert(0,'/mnt/workspace/ReCogDrive/1016-rl_representation_analysis/code')
from cloud_api import request

def execute(task,action):
 import websocket
 started=json.loads((Q/'claims'/task/'STARTED.json').read_text());node=started['owner']['node'];job=started['owner']['instance_id']
 assert task.startswith('b16_s21') and 'metric_cache_p' in task and started['allocation']['devices']==[]
 script=ROOT/'code/cache_process_snapshot_v1.py' if action=='snapshot' else ROOT/'code/cache_stalled_parent_finish_v1.py'
 command='python3 -u -B '+shlex.quote(str(script))+' --task '+shlex.quote(task)
 response=request('pai-dlc','2020-12-03','GetWebTerminal','GET',f'/api/v1/jobs/{job}/pods/{node}/webterminal',{'IsShared':'true'})
 ws=websocket.create_connection(response['WebTerminalUrl'],timeout=10,http_no_proxy=['*']);marker='CACHE_SCOPED_EXIT_'+uuid.uuid4().hex;out='';match=None;t=time.monotonic()
 try:
  ws.send(json.dumps(dict(operation='stdin',data=command+f"\nprintf '\\n{marker}:%s\\n' \"$?\"\n")))
  while time.monotonic()-t<90:
   try:v=json.loads(ws.recv())
   except websocket.WebSocketTimeoutException:continue
   if v.get('operation')=='stdout':out+=v.get('data','')
   match=re.search(r'\n'+marker+r':(\d+)\n',out.replace('\r',''))
   if match:break
 finally:ws.close()
 dest=ROOT/'resources/cache_worker_recovery_v4/remote';dest.mkdir(parents=True,exist_ok=True)
 path=dest/(task+'_'+action+'_'+str(time.time_ns())+'.txt');path.write_text(out)
 assert match and match.group(1)=='0',(task,'Inspect private transcript',str(path))
 return dict(task=task,action=action,transcript=str(path),status='REMOTE_TASK_SCOPED_CHECK_PASS')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['snapshot','finish']);p.add_argument('tasks',nargs='+');a=p.parse_args()
 with concurrent.futures.ThreadPoolExecutor(min(3,len(a.tasks))) as pool:
  for result in pool.map(lambda task:execute(task,a.action),a.tasks):print(json.dumps(result),flush=True)
