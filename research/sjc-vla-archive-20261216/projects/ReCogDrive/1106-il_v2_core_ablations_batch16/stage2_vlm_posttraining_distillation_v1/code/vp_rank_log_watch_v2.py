"""Read-only early rank-error alerts before a parent waits for NCCL timeout.

Only this scope's currently RUNNING formal training/generation task logs. No
process signals, task mutations, node commands or global scheduling changes.
"""
from vp_common_v2 import *
import re

ERROR=re.compile(r'Traceback \(most recent call last\)|(?:Runtime|FloatingPoint|ModuleNotFound|FileNotFound|Value|Timeout|DistBackend)Error:|AssertionError(?::|\s*$)',re.M)

def main():
    seen=set();folder=ROOT/'resources/rank_log_observer_v1'
    while True:
        state=read(ROOT/'resources/public_observer_v3/LIVE.json');alerts=[];checked=0
        for task in state['tasks']:
            if task['status']!='RUNNING' or task['group']!=GROUP:continue
            ident=task['id'];own=ROOT/'resources/submissions'/f'{ident}.json'
            if not own.exists():continue
            train=re.fullmatch(r'b16_vlm_(s\d+)_train_s(\d+)_(?:v\d+|tail(?:2)?_v\d+)',ident)
            generated=re.fullmatch(r'b16_vlm_(s\d+)_s(\d+)_(train|tune|test)_plans_v\d+',ident)
            if train:
                base=ROOT/'launches'/train[1].upper()/'formal'/f'segment{int(train[2]):02d}'
            elif generated:
                base=ROOT/'evaluation'/generated[1].upper()/f'segment{int(generated[2]):02d}'/generated[3].upper()/'generation/launch_v4'
            else:continue
            assert base.resolve().is_relative_to(ROOT.resolve())
            for path in base.glob('rank*.log'):
                checked+=1
                with path.open('rb') as source:
                    source.seek(max(0,path.stat().st_size-16384));tail=source.read().decode('utf8',errors='replace')
                match=ERROR.search(tail)
                if match is None:continue
                key=(ident,str(path));alert=dict(task=ident,node=task.get('node'),log=str(path),match=match.group(0),not_yet_method_failure=True)
                alerts.append(alert)
                if key not in seen:
                    destination=folder/'snapshots'/ident/(path.name+'.tail.txt');destination.parent.mkdir(parents=True,exist_ok=True)
                    if not destination.exists():destination.write_text(tail)
                    event=dict(kind='OWN_RANK_ERROR_CONTENT',time=stamp(),snapshot=ref(destination),**alert)
                    save(destination.with_suffix('.json'),event) if not destination.with_suffix('.json').exists() else None
                    print(json.dumps(event,ensure_ascii=False),flush=True);seen.add(key)
        save(folder/'LIVE.json',dict(status='ACTIVE_OWN_READ_ONLY_RANK_ERROR_OBSERVER',time=stamp(),pid=os.getpid(),
            source_monitor_time=state['time'],checked_logs=checked,current_alerts=alerts,no_process_or_task_or_node_changes=True),replace=True)
        if (ROOT/'acceptance/ALL_18_AND_REPORT_COMPLETE.json').exists():return
        time.sleep(60)

if __name__=='__main__':main()
