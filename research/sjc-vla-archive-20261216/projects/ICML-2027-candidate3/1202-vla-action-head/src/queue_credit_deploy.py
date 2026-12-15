"""Register target-specific observational caches, deterministic frame-local exports and native scoring."""
from queue_job import ROOT,submit
from residual_panel import read


def task(key,g,c,mem,p,argv,code,after=(),status=()):
    if (ROOT/'evidence'/f'{key}-submission.json').is_file():
        old=read(ROOT/'evidence'/f'{key}-submission.json')
        if old['after']!=list(after):raise ValueError('Prior dependencies changed')
        return key
    return submit(key,g,c,mem,p,argv,code,after,status)


if __name__=='__main__':
    for split in ('TUNE-dev','TUNE-confirmation','NAVHARD','TEST'):
        key=f'c3-1202-credit-real-{split.lower()}'
        menu=f'cache/policy-credit-v1/{split}'
        feature='c3-1202-policy-credit-feature-dev-v1' if split=='TUNE-dev' else task(key+'-features-v1',16,56,212,11,
            ['python','-B','-u','src/policy_credit_features.py','--split',split,'--out',menu],
            ['src/policy_credit_features.py','src/spatial_vlm_formal.py','src/spatial_vlm_head.py','src/on_node.sh','notes/credit-real-deploy.md'],
            status=['runs/readout-deploy-dsw/PASS.json'])
        out=f'runs/policy-credit-real-v1/{split}'
        pred=task(key+'-predict-v1',16,40,170,9 if split=='TUNE-dev' else 11,
            ['python','-B','-u','src/readout_deploy.py','--registration','evidence/policy-credit-v1/selection.json',
             '--split',split,'--out',out],['src/readout_deploy.py','src/policy_credit_train.py','src/on_node.sh','notes/credit-real-deploy.md'],
             [feature,'c3-1202-policy-credit-val-v1'],[menu+'/PASS.json','runs/readout-deploy-dsw/PASS.json'])
        args=['python','-B','-u','src/eval_run.py','--split',split.split('-')[0],'--predictions',out+'/policies.json',
              '--out',f'evidence/native/policy-credit-real-v1/{split}','--workers','27','--shards','2']
        if split.startswith('TUNE-'):args+=['--panel','evidence/native/tune-panels/'+split.split('-')[1]+'.json']
        if split=='NAVHARD':args+=['--versions','v2.2']
        task(key+'-native-v1',0,59,204,10 if split=='TUNE-dev' else 12,args,
             ['src/eval_run.py','src/native/score_many.py','src/native/score.py','src/on_node.sh','notes/credit-real-deploy.md'],[pred],[out+'/PASS.json'])
        print(split,'registered',flush=True)
