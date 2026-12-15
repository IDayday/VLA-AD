from queue_credit_deploy import task

if __name__=='__main__':
    for scope in ('TUNE-confirmation','TEST','TUNE-dev','NAVHARD'):
        n='c3-1202-three-references-'+scope.lower();dest='runs/three-references-v1/'+scope
        raw='evidence/native/three-references-v1/'+scope
        pred=task(n+'-predict-v1',0,3,15,7,['python','-B','-u','src/three_references.py','--scope',scope],
                  ['src/three_references.py','notes/three-references.md','src/on_node.sh'],
                  ['c3-1202-metric-first-history-'+scope.lower()+'-predict-v1'],['runs/three-references-v1/fixture/PASS.json'])
        argv=['python','-B','-u','src/eval_run.py','--split',scope.split('-')[0],'--predictions',dest+'/policies.json','--out',raw,
              '--workers','27','--shards','2']
        if scope.startswith('TUNE'):argv+=['--panel','evidence/native/tune-panels/'+scope.split('-')[1]+'.json']
        if scope=='NAVHARD':argv+=['--versions','v2.2']
        native=task(n+'-native-v1',0,59,195,8,argv,['src/eval_run.py','src/native/score_many.py','src/on_node.sh'],[pred],[dest+'/PASS.json'])
        task(n+'-report-v1',0,3,22,7,['python','-B','-u','src/three_references_report.py','--scope',scope],
             ['src/three_references_report.py','src/three_references.py','src/on_node.sh'],[native],[raw+'/PASS.json'])
        print(scope,flush=True)
