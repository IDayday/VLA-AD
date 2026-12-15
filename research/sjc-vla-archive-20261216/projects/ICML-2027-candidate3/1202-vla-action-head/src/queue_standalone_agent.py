from queue_credit_deploy import task

if __name__=='__main__':
    files=['src/standard_driving_agent.py','src/standard_agent_run.py','src/lazy_inertia.py','deploy/spatial-policy.json',
           'notes/standalone-agent.md','src/on_node.sh']
    early='c3-1202-standalone-agent-train-audit-v1'
    task(early,16,48,170,11,['python','-B','-u','src/standard_agent_run.py','--scope','TRAIN-audit'],
         files,[],['evidence/standard-agent-dsw-r2/PASS.json','cache/agentinput-inertia-v1/TRAIN-audit/predictions/PASS.json'])
    for scope in ('TUNE-dev','TUNE-confirmation','TEST','NAVHARD'):
        l=scope.lower();k='c3-1202-standalone-agent-'+l;dest='runs/standalone-agent-v1/'+scope
        native='evidence/native/standalone-agent-v1/'+scope;standard='c3-1202-agentinput-inertia-'+l+'-masks-v1'
        inputs=[early,standard]
        pred=task(k+'-calls-v1',16,48,170,11,['python','-B','-u','src/standard_agent_run.py','--scope',scope],
                files,inputs,['runs/standalone-agent-v1/TRAIN-audit/PASS.json', 'cache/agentinput-inertia-v1/'+scope+'/predictions/PASS.json'])
        args=['python','-B','-u','src/eval_run.py','--split',scope.split('-')[0],'--predictions',dest+'/policies.json',
              '--out',native,'--workers','27','--shards','2']
        if scope=='NAVHARD':args+=['--versions','v2.2']
        if scope.startswith('TUNE-'):args+=['--panel','evidence/native/tune-panels/'+scope.split('-')[1]+'.json']
        score=task(k+'-native-v1',0,58,195,11,args,['src/eval_run.py','src/native/score_many.py','src/on_node.sh'],[pred],[dest+'/PASS.json'])
        task(k+'-report-v1',0,4,18,9,['python','-B','-u','src/standalone_agent_report.py','--scope',scope],
             ['src/standalone_agent_report.py','src/on_node.sh'],[score],['evidence/agentinput-inertia-v1/opened-'+scope+'.json',native+'/PASS.json'])
