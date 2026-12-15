from queue_credit_deploy import task

if __name__=='__main__':
    for split in ('TUNE-dev','TUNE-confirmation','TEST','NAVHARD'):
        official='cache/agentinput-inertia-v1/'+split
        edge=task('c3-1202-legal-motion-'+split.lower()+'-v1',0,55,153,10,
             ['python','-B','-u','src/agentinput_memory_edges.py','--split',split,'--workers','46'],
             ['src/agentinput_memory_edges.py','src/credit_inertia_agentinput.py','src/credit_inertia.py','src/on_node.sh','notes/simscale-with-memory.md'],
             status=[official+'/observation/PASS.json','cache/agentinput-memory-edges-v1/fixture/PASS.json'])
        for scale in ['small','full']:
            k='c3-1202-augmemory-'+scale+'-'+split.lower()
            code=['src/augmented_memory_scores.py','src/augmented_memory_decide.py','src/on_node.sh','notes/simscale-with-memory.md']
            score=task(k+'-scores-v1',16,43,145,10,['python','-B','-u','src/augmented_memory_scores.py','--scale',scale,'--split',split],code,
                   status=[official+'/current/PASS.json',f'evidence/spatial-synthetic-readouts-{scale}-v1/selection.json','evidence/augmented-memory-dsw/rank-00.json'])
            pred=task(k+'-actions-v1',0,8,43,9,['python','-B','-u','src/augmented_memory_decide.py','--scale',scale,'--split',split],code,
                   [score,edge],[official+'/strict-ec/PASS.json'])
            out=f'runs/augmented-memory-{scale}-v1/{split}'
            cmd=['python','-B','-u','src/eval_run.py','--split',split.split('-')[0],'--predictions',out+'/policies.json',
                 '--out',f'evidence/native/augmented-memory-{scale}-v1/{split}','--workers','27','--shards','2']
            if split.startswith('TUNE-'):cmd+=['--panel','evidence/native/tune-panels/'+split.split('-')[1]+'.json']
            if split=='NAVHARD':cmd+=['--versions','v2.2']
            native=task(k+'-native-v1',0,59,211,10 if split in ('TEST','NAVHARD') else 11,cmd,['src/eval_run.py','src/native/score_many.py','src/on_node.sh'],[pred],[out+'/PASS.json'])
            task(k+'-report-v1',0,8,38,9,['python','-B','src/augmented_memory_report.py','--scale',scale,'--split',split],
                 ['src/augmented_memory_report.py','src/navhard_recording_clusters.py','src/native/paired_native.py','src/on_node.sh'],[native])
        print(split,flush=True)
