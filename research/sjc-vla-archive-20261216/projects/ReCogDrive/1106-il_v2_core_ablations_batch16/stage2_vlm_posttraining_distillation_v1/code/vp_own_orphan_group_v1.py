"""Audit/clean only one proven-complete own task group; never touch workers."""
from vp_common_v2 import *
import argparse,shlex,re

def main(a):
    assert re.fullmatch(r'b16_vlm_s\d+_train_s\d+_v\d+',a.task)
    queue=Path('/mnt/workspace/compute-pool/pools/main');spec=read(queue/'tasks'/(a.task+'.json'));start=read(queue/'claims'/a.task/'STARTED.json')
    assert spec['group']==GROUP and spec['resources']['gpus']==16
    argv=spec['argv'];exp=argv[argv.index('--experiment')+1];segment=int(argv[argv.index('--segment')+1]);proof=ROOT/'runs'/exp/'formal'/f'segment{segment:02d}/COMPLETE.json';d=read(proof)
    assert d['world']==16 and len(d['rank_statistics'])==16 and not d['engineering_only'] and len({x['actor_digest'] for x in d['rank_statistics']})==1
    owner=start['owner'];job=owner['instance_id'];pod=owner['node'];assert pod==job+'-master-0'
    constants=dict(pgid=start['pgid'],boot=start['identity']['boot'],namespace=start['node_identity']['pid_namespace'],start_ticks=int(start['identity']['start_ticks']),task=a.task,terminate=a.mode=='terminate')
    src='C='+repr(constants)+'''\nfrom pathlib import Path
import os,json,signal,time
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==C['boot']
assert os.readlink('/proc/self/ns/pid')==C['namespace']
def members():
 out=[]
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:
   fields=(p/'stat').read_text().rsplit(')',1)[1].split()
   if int(fields[2])!=C['pgid'] or fields[0]=='Z':continue
   out.append(dict(pid=int(p.name),ppid=int(fields[1]),state=fields[0],start_ticks=int(fields[19]),argv=(p/'cmdline').read_bytes().decode(errors='replace').split('\\x00')[:-1]))
  except (OSError,ValueError):pass
 return out
before=members()
assert all(x['start_ticks']>=C['start_ticks'] for x in before),before
leader=Path('/proc')/str(C['pgid'])
if leader.exists():
 f=(leader/'stat').read_text().rsplit(')',1)[1].split()
 assert int(f[19])==C['start_ticks'] and f[0]=='Z','Task leader is still live; refusing orphan cleanup'
if C['terminate'] and before:
 os.killpg(C['pgid'],signal.SIGTERM)
 for _ in range(10):
  if not members():break
  time.sleep(1)
 for entry in members():
  p=Path('/proc')/str(entry['pid'])
  try:
   f=(p/'stat').read_text().rsplit(')',1)[1].split()
   assert int(f[19])==entry['start_ticks'] and int(f[2])==C['pgid']
   os.kill(entry['pid'],signal.SIGKILL)
  except ProcessLookupError:pass
 time.sleep(2)
after=members()
print('VP_TASK_GROUP_RESULT='+json.dumps(dict(task=C['task'],pgid=C['pgid'],mode='terminate' if C['terminate'] else 'audit',before=before,after=after,no_other_group_or_resident_signal=True)),flush=True)
if C['terminate']:assert not after,after
'''
    sys.path.insert(0,str(W/'1016-rl_representation_analysis/code'))
    from cloud_api import request
    import websocket
    state=request('pai-dlc','2020-12-03','GetJob','GET','/api/v1/jobs/'+job);assert state['Status']=='Running'
    access=request('pai-dlc','2020-12-03','GetWebTerminal','GET',f'/api/v1/jobs/{job}/pods/{pod}/webterminal',{'IsShared':'true'})
    connection=websocket.create_connection(access['WebTerminalUrl'],timeout=15,http_no_proxy=['*']);marker='VP_EXIT_'+uuid.uuid4().hex;output=''
    try:
        connection.send(json.dumps(dict(operation='stdin',data='python3 -B -c '+shlex.quote(src)+f"\nprintf '\\n{marker}:%s\\n' \"$?\"\n")))
        deadline=time.monotonic()+55;match=None
        while time.monotonic()<deadline:
            try:message=json.loads(connection.recv())
            except websocket.WebSocketTimeoutException:continue
            if message.get('operation')=='stdout':output+=message.get('data','')
            match=re.search(r'\r?\n'+marker+r':(\d+)\r?\n',output)
            if match:break
    finally:connection.close()
    assert match and match.group(1)=='0','Own group audit failed; terminal URL and raw output are not retained'
    lines=re.findall(r'\r?\nVP_TASK_GROUP_RESULT=(\{[^\r\n]+\})',output);assert lines
    result=json.loads(lines[-1]);result.update(status='PASS_OWN_COMPLETED_TASK_ORPHAN_'+a.mode.upper(),scientific_complete=ref(proof),node=pod,source_start=ref(queue/'claims'/a.task/'STARTED.json'),time=stamp())
    save(ROOT/'resources/orphan_audits'/f'{a.task}_{a.mode}_V1.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--mode',choices=['audit','terminate'],default='audit');main(p.parse_args())
