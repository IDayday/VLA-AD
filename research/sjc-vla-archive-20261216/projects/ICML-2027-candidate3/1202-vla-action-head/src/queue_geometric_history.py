from queue_credit_deploy import task


def register():
    gate='runs/geometric-history-v1/TRAIN-fixture/PASS.json'
    for scope in ('TUNE-dev','TUNE-confirmation','TEST','NAVHARD'):
        k='c3-1202-geometric-history-'+scope.lower();dev=scope=='TUNE-dev';pred='runs/geometric-history-v1/'+scope
        folder='evidence/native/geometric-history-v1/'+scope
        needed=['c3-1202-agentinput-inertia-'+scope.lower()+'-masks-v1']
        if not dev:needed+=['c3-1202-geometric-history-tune-dev-report-v1']
        make=task(k+'-predict-v1',0,40,105,11 if dev else 12,
            ['python','-B','-u','src/geometric_history.py','--scope',scope,'--workers','38'],
            ['src/geometric_history.py','notes/geometric-history-control.md','src/on_node.sh'],needed,[gate])
        args=['python','-B','-u','src/eval_run.py','--split',scope.split('-')[0],'--predictions',pred+'/policies.json','--out',folder,
               '--workers','27','--shards','2']
        if scope.startswith('TUNE'):args+=['--panel','evidence/native/tune-panels/'+scope.split('-')[1]+'.json']
        if scope=='NAVHARD':args+=['--versions','v2.2']
        score=task(k+'-native-v1',0,58,200,11 if dev else 12,args,
                   ['src/eval_run.py','src/native/score_many.py','src/on_node.sh'],[make],[pred+'/PASS.json'])
        task(k+'-report-v1',0,3,12,10,['python','-B','-u','src/geometric_history_report.py','--scope',scope],
             ['src/geometric_history_report.py','src/geometric_history.py','src/on_node.sh'],[score],[folder+'/PASS.json'])
        print(scope,flush=True)


if __name__=='__main__':register()
