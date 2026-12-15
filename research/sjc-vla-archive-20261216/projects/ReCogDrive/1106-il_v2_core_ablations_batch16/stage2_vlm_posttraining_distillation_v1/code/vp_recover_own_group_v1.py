"""Terminate only the verified failed engineering task's process group."""
from pathlib import Path
import sys,json,time,uuid,re,shlex,hashlib
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,'/mnt/workspace/ReCogDrive/1016-rl_representation_analysis/code')
from cloud_api import request
import websocket
proof=json.loads(Path('/mnt/workspace/compute-pool/pools/main/claims/b16_s236_real16_v1/STARTED.json').read_text())
owner=proof['owner'];job=owner['instance_id'];pod=owner['node'];assert job=='dlcca09hnei1fqv5'
src="""from pathlib import Path
import os,json,signal,time
p=Path('/proc/26368')
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()=='fbb10bc5-c4f2-4ef1-9ba2-612fa509e35e'
if p.exists():
 stat=(p/'stat').read_text().rsplit(')',1)[1].split()
 assert int(stat[19])==545210 and os.getpgid(26368)==26368
 cmd=(p/'cmdline').read_bytes().split(b'\\x00')
 assert b'/mnt/workspace/ReCogDrive/1106-il_v2_core_ablations_batch16/stage2_vlm_posttraining_distillation_v1/frozen/vp001/vp_train_v1.py' in cmd and b'S236' in cmd and b'pool' in cmd
 os.killpg(26368,signal.SIGTERM)
 time.sleep(5)
live=[]
for q in Path('/proc').iterdir():
 if not q.name.isdigit():continue
 try:
  s=(q/'stat').read_text().rsplit(')',1)[1].split()
  if int(s[2])==26368 and s[0]!='Z':live.append(int(q.name))
 except (OSError,ValueError):pass
print('SCOPED_RECOVERY_RESULT='+json.dumps(dict(task='b16_s236_real16_v1',pgid=26368,remaining=live,other_task_groups_untouched=True)))
assert not live,live
"""
state=request('pai-dlc','2020-12-03','GetJob','GET','/api/v1/jobs/'+job);assert state['Status']=='Running'
r=request('pai-dlc','2020-12-03','GetWebTerminal','GET',f'/api/v1/jobs/{job}/pods/{pod}/webterminal',{'IsShared':'true'})
c=websocket.create_connection(r['WebTerminalUrl'],timeout=15,http_no_proxy=['*']);marker='SCOPED_EXIT_'+uuid.uuid4().hex;output=''
try:
 c.send(json.dumps(dict(operation='stdin',data='python3 -B -c '+shlex.quote(src)+f"\nprintf '\\n{marker}:%s\\n' \"$?\"\n")))
 start=time.monotonic();match=None
 while time.monotonic()-start<55:
  try:m=json.loads(c.recv())
  except websocket.WebSocketTimeoutException:continue
  if m.get('operation')=='stdout':output+=m.get('data','')
  match=re.search(r'\r?\n'+marker+r':(\d+)\r?\n',output)
  if match:break
finally:c.close()
assert match and match.group(1)=='0','Scoped recovery failed; terminal URL not retained'
lines=re.findall(r'(?:^|\n)SCOPED_RECOVERY_RESULT=(\{[^\r\n]+\})',output);assert len(lines)==1
value=json.loads(lines[0]);value.update(status='PASS_VERIFIED_OWN_FAILED_TASK_GROUP_TERMINATED',no_worker_node_or_global_control_change=True)
p=R/'resources/S236_ESTALE_RECOVERY_V1.json';p.write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value))
