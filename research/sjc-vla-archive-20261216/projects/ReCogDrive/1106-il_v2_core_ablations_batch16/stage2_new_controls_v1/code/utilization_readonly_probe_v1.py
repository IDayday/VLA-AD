"""Read-only six-second host/memory sample; no model load, arithmetic or allocation."""
from pathlib import Path
import json,os,time
def cpu():return [int(x) for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:]]
def net():
    rows={}
    for line in Path('/proc/net/dev').read_text().splitlines()[2:]:
        name,values=line.split(':');v=values.split();rows[name.strip()]=[int(v[0]),int(v[8])]
    return rows
if __name__=='__main__':
    a=cpu();na=net();start=time.monotonic();time.sleep(6);elapsed=time.monotonic()-start;b=cpu();nb=net()
    delta=[v-u for u,v in zip(a,b)];total=sum(delta[:8]);idle=delta[3];iowait=delta[4]
    memory={line.split(':')[0]:int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemTotal:','MemAvailable:','Dirty:','Writeback:'))}
    states={};counts={};rss=0
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
            role='GPU_inference' if 'b16_feedback_worker.py' in cmd else 'CPU_score_child' if 'multiprocessing.spawn' in cmd else None
            if role is None:continue
            state=(p/'stat').read_text().split(') ',1)[1].split()[0];states[role+':'+state]=states.get(role+':'+state,0)+1
            counts[role]=counts.get(role,0)+1
        except OSError:pass
    pressures={name:Path('/proc/pressure',name).read_text().strip() for name in ['cpu','io','memory']}
    import torch
    devices=[]
    for i in range(torch.cuda.device_count()):
        free,capacity=torch.cuda.mem_get_info(i);devices.append(dict(index=i,free_GiB=free/(1<<30),total_GiB=capacity/(1<<30)))
    result=dict(status='READ_ONLY_UTILIZATION_RESOURCE_SAMPLE',node=os.uname().nodename,
        cpu_busy_percent=100*(total-idle-iowait)/max(total,1),cpu_iowait_percent=100*iowait/max(total,1),
        effective_affinity_cpus=len(os.sched_getaffinity(0)),sample_seconds=elapsed,memory_kib=memory,
        process_roles=counts,process_states=states,pressure=pressures,devices=devices,
        network_MiB_per_second={k:dict(receive=(nb[k][0]-na[k][0])/elapsed/(1<<20),transmit=(nb[k][1]-na[k][1])/elapsed/(1<<20)) for k in na if k!='lo'},
        no_GPU_arithmetic_or_model_loading=True,no_process_or_scheduler_change=True)
    print('UTILIZATION_RESOURCE_SAMPLE_JSON='+json.dumps(result),flush=True)
