"""Task-scoped terminal process/memory checks after natural drain; no cloud release."""
from pathlib import Path
import concurrent.futures,hashlib,json,re,shlex,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'resources/node_replacement_20261108_v1'
sys.path.insert(0,'/mnt/workspace/ReCogDrive/1016-rl_representation_analysis/code')
from cloud_api import request

def one(node,groups):
    import websocket
    job=node.removesuffix('-master-0')
    state=request('pai-dlc','2020-12-03','GetJob','GET','/api/v1/jobs/'+job)
    assert state['Status']=='Running'
    assert any(p['PodId']==node and p['Status']=='Running' for p in state['Pods'])
    response=request('pai-dlc','2020-12-03','GetWebTerminal','GET',
        f'/api/v1/jobs/{job}/pods/{node}/webterminal',{'IsShared':'true'})
    source='''from pathlib import Path
import json,os
groups=GROUPS
live=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  s=(p/'stat').read_text().split()
  if int(s[4]) in groups and s[2]!='Z':live.append(dict(pid=int(p.name),pgid=int(s[4]),state=s[2]))
 except (OSError,ValueError):pass
assert not live,live
import torch
assert torch.cuda.device_count()==16
devices=[]
for i in range(16):
 with torch.cuda.device(i):
  free,total=torch.cuda.mem_get_info();devices.append(dict(index=i,name=torch.cuda.get_device_name(i),free_GiB=free/(1<<30),total_GiB=total/(1<<30)))
assert all(d['free_GiB']>90 for d in devices),devices
print('IDLE_GPU_PROOF_JSON='+json.dumps(dict(node=os.uname().nodename,boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),old_task_process_groups=groups,no_old_task_group_processes_alive=True,devices=devices,only_memory_status_queried_no_arithmetic=True)),flush=True)
'''.replace('GROUPS',repr(groups))
    command='python3 -B -c '+shlex.quote(source)
    marker='DRAIN_CHECK_EXIT_'+uuid.uuid4().hex
    connection=websocket.create_connection(response['WebTerminalUrl'],timeout=15,http_no_proxy=['*'])
    output='';started=time.monotonic();match=None
    try:
        connection.send(json.dumps(dict(operation='stdin',data=command+f"\nprintf '\\n{marker}:%s\\n' \"$?\"\n")))
        while time.monotonic()-started<120:
            try:message=json.loads(connection.recv())
            except websocket.WebSocketTimeoutException:continue
            if message.get('operation')=='stdout':output+=message.get('data','')
            match=re.search(r'\r?\n'+marker+r':(\d+)\r?\n',output)
            if match:break
    finally:connection.close()
    transcript=OUT/(job+'_IDLE_TERMINAL.txt');transcript.write_text(output)
    assert match and match.group(1)=='0',(node,'terminal verification failed')
    rows=re.findall(r'(?:^|\n)IDLE_GPU_PROOF_JSON=(\{[^\r\n]+\})',output)
    assert len(rows)==1,(node,'missing structured proof')
    proof=json.loads(rows[0]);assert proof['node']==node
    proof.update(status='PASS_NODE_OLD_TASK_GROUPS_GONE_16_GPU_MEMORY_RECLAIMED',
        terminal_transcript=dict(path=str(transcript.resolve()),sha256=hashlib.sha256(transcript.read_bytes()).hexdigest()),
        no_cloud_node_release_or_worker_restart=True)
    return proof

def main():
    assert json.loads((OUT/'NATURAL_DRAIN_ACCEPTANCE_V1.json').read_text())['no_inflight_or_unresolved_claims']
    assert json.loads(Path('/mnt/workspace/compute-pool/pools/main/CONTROL.json').read_text())['status']=='PAUSED'
    manifest=json.loads((OUT/'QUEUE_PRESERVATION_V1.json').read_text());allowed=set(manifest['allowed_nodes'])
    snap=json.loads((OUT/'PAUSE_SNAPSHOT_V1.json').read_text())
    rows=[(n['node'],[t['pid'] for t in n.get('tasks',[])]) for n in snap['nodes'] if n['node'] in allowed]
    assert len(rows)==6
    def safe_one(row):
        try:return one(*row)
        except Exception as error:
            # Transport errors can contain temporary URLs; retain no such text.
            raise RuntimeError('Idle verification failed for '+row[0]+': '+type(error).__name__) from None
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        proofs=list(pool.map(safe_one,rows))
    result=dict(status='PASS_ALL_SIX_PHYSICAL_NODES_IDLE_AFTER_NATURAL_DRAIN',nodes=proofs,
        all_96_cards_free_over_90_GiB=True,no_node_released=True,temporary_cloud_credentials_not_saved=True)
    with (OUT/'PHYSICAL_IDLE_ACCEPTANCE_V1.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print('ALL_SIX_PHYSICAL_NODES_VERIFIED_IDLE',flush=True)

if __name__=='__main__':main()
