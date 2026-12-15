"""User correction: preferences are priorities, never artificial dependency gates."""
from pathlib import Path
import copy
import sys
from s201_actual_matching_v1 import save

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import Pool,atomic,read,stamp,digest


def main():
    pool=Pool('/mnt/workspace/compute-pool/pools/main')
    folder=ROOT/'resources/S207_PRIORITY_ONLY_OVERRIDE_V1';folder.mkdir(exist_ok=False)
    records=[];preserved=[]
    for index in range(3,12):
        graph=read(ROOT/f'resources/static{index:02d}_TASK_GRAPH_V1.json')
        library=read(graph['library']['path']);K=library['K'];offset={32:3000,8:4000,4:5000}[K]
        for ident in graph['tasks']:
            path=pool.path/'tasks'/(ident+'.json');lock=pool.path/'claims'/ident
            if (pool.path/'results'/(ident+'.json')).exists():preserved.append(ident);continue
            try:lock.mkdir(exist_ok=False)
            except FileExistsError:preserved.append(ident);continue
            try:
                if (pool.path/'results'/(ident+'.json')).exists():preserved.append(ident);continue
                old=read(path);assert old['group']=='b16_s2_static_libraries_v1'
                # Recover each original phase priority from the preserved
                # original submission. All scientific `after` dependencies stay.
                original=read(ROOT/'resources/tasks'/(ident+'.json'))
                new=copy.deepcopy(old);new['priority']=offset+original['priority']
                new['requires_status']=[c for c in old['requires_status'] if not (
                    'S207_RELEASE_AFTER_OTHER_EXPERIMENTS_V1.json' in c['path'] or
                    'S207_K32_GROUP_ACCEPTANCE_V1.json' in c['path'] or
                    'S207_K8_GROUP_ACCEPTANCE_V1.json' in c['path'] or
                    'extra_RL_K32_transfer_v1/resources/DELIVERY_ACCEPTANCE_V1.json' in c['path'])]
                assert new['after']==original['after']
                assert new['requires_status']==original['requires_status']
                for field in ['argv','code_files','resources','environment','required_paths','labels']:
                    assert new[field]==original[field]
                atomic(folder/(ident+'.json'),dict(status='USER_AUTHORIZED_PRIORITY_ONLY_OVERRIDE',time=stamp(),
                    id=ident,K=K,original_task=old,revised_task=new,original_digest=digest(old),revised_digest=digest(new),
                    only_scheduling_metadata_changed=True,scientific_dependencies_unchanged=True),exclusive=True)
                atomic(path,new);records.append(dict(id=ident,K=K,priority=new['priority']))
            finally:lock.rmdir()
    save(ROOT/'resources/S207_PRIORITY_ONLY_OVERRIDE_V1.json',dict(
        status='ACTIVE_S207_PRIORITY_ONLY_NO_ARTIFICIAL_BARRIERS',time=stamp(),
        revised_tasks=records,preserved_running_or_finished_tasks=preserved,
        K_priority_offsets={'32':3000,'8':4000,'4':5000},
        original_scientific_dependencies_preserved=True,
        obsolete_scheduling_gates_removed=True,no_global_scheduler_or_control_change=True,
        rule='All other ready higher-priority tasks first; K32 then K8 then K4 by priority. Lower priority may fill resources while higher-priority dependencies are unmet.',
        previous_scheduling_gate_receipts_are_historical_only=True))
    print('S207_PRIORITY_ONLY_APPLIED',len(records),'PRESERVED',len(preserved),flush=True)


if __name__=='__main__':main()
