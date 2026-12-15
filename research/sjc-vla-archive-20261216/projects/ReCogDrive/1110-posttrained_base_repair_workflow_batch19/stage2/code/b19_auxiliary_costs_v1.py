"""Separate nonresearch queue filler costs from every scientific recipe."""
from b19_common import *


def main():
    assert read(ROOT/'acceptance/RESOURCE_RELEASE_V1.json')['status']=='PASS_SIX_USER_AUTHORIZED_DLC_INSTANCES_RELEASED_AND_RETIRED'
    pool=Path('/mnt/workspace/compute-pool/pools/main');rows=[];unallocated=[]
    for p in (ROOT/'auxiliary_gpu_fill_v1/submissions').glob('*.json'):
        entry=read(p);ident=entry['id'];spec=read(pool/'tasks'/(ident+'.json'))
        assert spec['group']=='b16_b19_authorized_idle_fill_v1'
        start=pool/'claims'/ident/'STARTED.json';end=pool/'results'/(ident+'.json')
        if not start.exists():
            assert not end.exists();unallocated.append(ident);continue
        assert end.exists(),('auxiliary_task_not_closed',ident)
        a,b=read(start),read(end)
        seconds=(datetime.datetime.fromisoformat(b['time'])-datetime.datetime.fromisoformat(a['time'])).total_seconds()
        assert seconds>=0 and spec['resources']['gpus']==16
        rows.append(dict(task=ident,status=b['status'],node=b['node'],seconds=seconds,
            allocated_GPU_hours=16*seconds/3600,reserved_CPU_hours=spec['resources']['cpus']*seconds/3600,
            scientific_training=False,start=ref(start),end=ref(end),spec=ref(pool/'tasks'/(ident+'.json'))))
    save(ROOT/'analysis/NONRESEARCH_AUXILIARY_COSTS_V1.json',dict(status='PASS_SEPARATE_NONRESEARCH_AUXILIARY_RESOURCE_LEDGER',
        time=stamp(),rows=rows,allocated_GPU_hours=sum(x['allocated_GPU_hours'] for x in rows),
        reserved_CPU_hours=sum(x['reserved_CPU_hours'] for x in rows),unallocated_queued_tasks=unallocated,
        no_allocation_cost_assigned_to_queued_tasks=True,excluded_from_every_scientific_recipe=True,
        not_a_monetary_bill_or_useful_scientific_compute=True))
    print('B19_NONRESEARCH_AUX_COSTS_PASS',len(rows),len(unallocated),flush=True)


if __name__=='__main__':main()
