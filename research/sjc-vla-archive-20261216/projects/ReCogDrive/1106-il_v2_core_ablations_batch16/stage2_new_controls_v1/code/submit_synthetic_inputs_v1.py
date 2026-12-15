"""Lowest-priority reusable inputs, actual16 inference gates and true component feedback."""
from s215_common_v1 import *
import subprocess
def main():
    for filename in ['SYNTHETIC_CACHE_DSW_ACCEPTANCE_V1.json','SYNTHETIC_GENERATION_DSW_ACCEPTANCE_V1.json',
                     'SYNTHETIC_PRODUCTION_METRIC_DSW_ACCEPTANCE_V1.json']:
        assert read(ROOT/'resources'/filename)['status'].startswith('PASS')
    priority=read(ROOT/'resources/SYN_LOWEST_PRIORITY_V1.json')['priority']
    codes=[ROOT/'code'/name for name in ['s215_common_v1.py','synthetic_cache_v1.py','synthetic_generation_v1.py',
        'synthetic_il_inputs_v1.py','synthetic_pickle_compat_v1.py','synthetic_real16_accept_v1.py','synthetic_metric_v1.py']]
    codes += [B16/'frozen/train_v1/b13_common.py',B16/'frozen/train_v1/b13_il_core.py',B16/'frozen/feedback_v1/b16_cross_kv.py']
    tasks=[];domains=[]
    for short,domain,group in [('s216','enterprise','b16_s216_enterprise_build_v1'),('s217','SimScale','b16_s217_scoring_aux_v1')]:
        eligible=f'b16_{short}_authoritative_source_eligibility_v2'
        def submit(suffix,gpu,cpu,mem,args,needs):
            ident=f'b16_{short}_{suffix}_v1';cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group',group,
                '--gpus',str(gpu),'--cpus',str(cpu),'--mem-gb',str(mem),'--priority',str(priority),'--stall-seconds','2400']
            for dep in needs:cmd+=['--after',dep]
            for p in codes:cmd+=['--code',str(p)]
            d=json.loads(subprocess.check_output(cmd+['--','{python}','-u','-B']+list(map(str,args)),text=True))
            save(ROOT/'resources/tasks'/f'{ident}.json',d);tasks.append(ident);return ident
        caches=[submit(f'metric_cache_p{i:02d}',0,12,64,[ROOT/'code/synthetic_cache_v1.py','worker','--domain',domain,
            '--shard',i,'--shards','4','--workers','8'],[eligible]) for i in range(4)]
        cache_merge=submit('metric_cache_merge',0,12,64,[ROOT/'code/synthetic_cache_v1.py','merge','--domain',domain,'--shards','4'],caches)
        gate=submit('generation_real16',16,160,768,[ROOT/'code/synthetic_generation_v1.py','launch','--domain',domain,'--scope','real16'],[eligible])
        accepted=submit('generation_real16_accept',0,12,64,[ROOT/'code/synthetic_real16_accept_v1.py','--domain',domain],[gate])
        generations=[submit(f'generation_p{i:02d}',16,160,768,[ROOT/'code/synthetic_generation_v1.py','launch','--domain',domain,
            '--shard',i,'--shards','4'],[accepted]) for i in range(4)]
        generation_merge=submit('generation_merge',0,12,64,[ROOT/'code/synthetic_generation_v1.py','merge','--domain',domain],generations)
        labels=[submit(f'component_labels_p{i:02d}',0,12,64,[ROOT/'code/synthetic_metric_v1.py','worker','--domain',domain,
            '--shard',i,'--shards','4','--workers','8'],[cache_merge,generation_merge]) for i in range(4)]
        label_merge=submit('component_labels_merge',0,12,64,[ROOT/'code/synthetic_metric_v1.py','merge','--domain',domain],labels)
        domains.append(dict(domain=domain,group=group,eligibility=eligible,cache_merge=cache_merge,
            generation_real16=gate,generation_real16_accept=accepted,generation_merge=generation_merge,label_merge=label_merge))
    save(ROOT/'resources/SYNTHETIC_INPUT_TASK_GRAPH_V1.json',dict(status='SUBMITTED_REUSABLE_SYNTHETIC_CURRENT_IL_INPUTS_AND_OFFICIAL_LABELS',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),priority=priority,domains=domains,tasks=tasks,
        no_node_binding=True,no_queued_task_modified=True,all_formal_inference_four_processes_per_GPU=True,
        no_stacked_training=True,DSW_gates=[ref(ROOT/'resources'/p) for p in ['SYNTHETIC_CACHE_DSW_ACCEPTANCE_V1.json',
            'SYNTHETIC_GENERATION_DSW_ACCEPTANCE_V1.json','SYNTHETIC_PRODUCTION_METRIC_DSW_ACCEPTANCE_V1.json']]))
    print('SYNTHETIC_LOWEST_PRIORITY_INPUT_AND_LABEL_TASKS_SUBMITTED',len(tasks),priority,flush=True)
if __name__=='__main__':main()
