"""Read only the exact stalled own task; recover only proven idle unchanged group.

This short infrastructure diagnostic needs its owning PID namespace. It is not
a GPU experiment and is not charged to either scientific model. It runs after
the current GPU segment naturally finishes; never stops that training segment.
"""
from b21_common_v1 import *
import socket,signal

TASK='b21_independent_Base_official_score_cost_v2'
NODE='dlcyu96a3b10d9qe-master-0'


def process(pid):
    folder=Path('/proc')/str(pid)
    try:
        values=(folder/'stat').read_text().rpartition(')')[2].split()
        args=[s for s in (folder/'cmdline').read_bytes().decode().split('\0') if s]
        return dict(pid=int(pid),state=values[0],ppid=int(values[1]),pgrp=int(values[2]),
            CPU_ticks=int(values[11])+int(values[12]),start_ticks=values[19],threads=int(values[17]),
            wchan=(folder/'wchan').read_text().strip(),args=args[:16])
    except (OSError,ValueError,IndexError,UnicodeError):return None


def members(pgrp):
    rows=[]
    for folder in Path('/proc').iterdir():
        if folder.name.isdigit():
            row=process(folder.name)
            if row and row['pgrp']==pgrp:rows.append(row)
    return sorted(rows,key=lambda r:r['pid'])


def output_state():
    folder=ROOT/'shared_prefix/Base_scoring_v1/TRAIN';count=0;latest=0.
    for case in folder.iterdir():
        path=case/'COMPLETE.json'
        if path.exists():count+=1;latest=max(latest,path.stat().st_mtime)
    return dict(completed=count,last_output_epoch=latest)


def main():
    assert socket.gethostname()==NODE
    owner=read(POOL/'claims'/TASK/'STARTED.json');identity=owner['identity'];pid=identity['pid'];group=owner['pgid']
    assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==identity['boot']
    current=process(pid);assert current and current['start_ticks']==identity['start_ticks']
    assert current['pgrp']==group and group!=os.getpgrp()
    assert any(arg.endswith('/b21_no_fill_cpu_job_v1.py') for arg in current['args'])
    assert any(arg.endswith('/b21_base_score_v2.py') for arg in owner['command'])
    before=members(group);outputs=output_state();time.sleep(4);after=members(group);next_outputs=output_state()
    tick_before={r['pid']:r['CPU_ticks'] for r in before}
    cpu_ticks=sum(max(0,r['CPU_ticks']-tick_before.get(r['pid'],r['CPU_ticks'])) for r in after)
    proven_stall=outputs==next_outputs and time.time()-outputs['last_output_epoch']>600 and cpu_ticks==0
    folder=ROOT/'resources/Base_CPU_recovery_v1';folder.mkdir(parents=True,exist_ok=True)
    save(folder/'BEFORE.json',dict(status='READONLY_EXACT_OWN_CPU_TASK_DIAGNOSTIC',time=stamp(),
        task=TASK,node=NODE,identity=identity,before=before,after=after,outputs=outputs,
        CPU_ticks_over_four_seconds=cpu_ticks,proven_idle_no_output_stall=proven_stall,
        reference_API_terminal_requires_interactive_SSO=True,
        no_training_or_foreign_process_in_target_group=True))
    if not proven_stall:
        save(folder/'NOT_STOPPED.json',dict(status='NOT_STOPPED_NOT_PROVEN_FULLY_IDLE',time=stamp(),CPU_ticks=cpu_ticks))
        print('B21_CPU_DIAGNOSTIC_NO_PROCESS_STOPPED',cpu_ticks,flush=True);return
    assert process(pid)['start_ticks']==identity['start_ticks'] and os.getpgid(pid)==group
    os.killpg(group,signal.SIGTERM)
    for _ in range(100):
        alive=[row for row in members(group) if row['state']!='Z']
        if not alive:break
        time.sleep(.2)
    assert not alive,('No force kill performed; still waiting exact own group',[r['pid'] for r in alive])
    guard=ROOT/'resources/no_fill_measurements_v1'/NODE/(TASK+'.json')
    old=read(guard);save(folder/'PREVIOUS_ACTIVE_GUARD.json',old)
    save(guard,dict(status='INACTIVE',phase='ABORTED_EXACT_OWNER_GROUP_VERIFIED_STOPPED',time=stamp(),
        updated_epoch=time.time(),node=NODE,task=TASK,recovery_evidence=str(folder/'BEFORE.json')),replace=True)
    save(folder/'STOPPED.json',dict(status='PASS_STOPPED_ONLY_PROVEN_STALLED_OWN_BASE_CPU_GROUP',time=stamp(),
        task=TASK,node=NODE,pgid=group,identity=identity,all_owned_processes_stopped=True,
        completed_outputs_retained=outputs['completed'],output_directory_unmodified=True,
        signal='SIGTERM',no_GPU_training_process_signalled=True,
        original_queue_failure_must_remain_visible=True,
        hypothesis='Unbounded ProcessPool.map stalled after the initial 65 chunks; bounded scheduling will be checked independently',
        measured_process_CPU_seconds=sum(row['CPU_ticks'] for row in after)/os.sysconf('SC_CLK_TCK')))
    print('B21_CPU_OWN_STALL_RECOVERED',TASK,outputs['completed'],flush=True)


if __name__=='__main__':main()
