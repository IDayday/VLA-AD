from queue_credit_deploy import task

if __name__=='__main__':
    for scale in ('small','full'):
        prefix=f'c3-1202-spatial-synthetic-{scale}'
        code=['src/spatial_synthetic_assess.py','src/spatial_synthetic_train.py','src/policy_credit_assess.py',
              'src/on_node.sh','notes/spatial-synthetic-fit.md']
        deps=[f'c3-1202-spatial-synthetic-fit-{scale}-{c}-r2' for c in ('joint','noec')]
        select=task(prefix+'-select-v1',0,8,40,10 if scale=='small' else 11,
            ['python','-B','-u','src/spatial_synthetic_assess.py','--scale',scale,'select'],code,deps)
        task(prefix+'-hold-v1',0,8,42,10 if scale=='small' else 11,
            ['python','-B','-u','src/spatial_synthetic_assess.py','--scale',scale,'hold'],code,[select])
        registration=f'evidence/spatial-synthetic-readouts-{scale}-v1/selection.json'
        for split in ('TUNE-dev','NAVHARD','TEST','TUNE-confirmation'):
            k=prefix+'-'+split.lower()
            feat='c3-1202-policy-credit-feature-dev-v1' if split=='TUNE-dev' else 'c3-1202-credit-real-'+split.lower()+'-features-v1'
            out=f'runs/spatial-synthetic-deploy-{scale}-v1/{split}'
            pred=task(k+'-deploy-v1',16,42,165,11,['python','-B','-u','src/readout_deploy.py','--registration',registration,
               '--prefix','psyn','--split',split,'--out',out],['src/readout_deploy.py','src/policy_credit_train.py','notes/spatial-synthetic-fit.md','src/on_node.sh'],
               [feat,select],['runs/readout-deploy-dsw/PASS.json',registration])
            args=['python','-B','-u','src/eval_run.py','--split',split.split('-')[0],'--predictions',out+'/policies.json',
                  '--out',f'evidence/native/spatial-synthetic-{scale}-v1/{split}','--workers','27','--shards','2']
            if split=='NAVHARD':args+=['--versions','v2.2']
            if split.startswith('TUNE-'):args+=['--panel','evidence/native/tune-panels/'+split.split('-')[1]+'.json']
            task(k+'-native-v1',0,59,210,12,args,['src/eval_run.py','src/native/score_many.py','src/on_node.sh','notes/spatial-synthetic-fit.md'],[pred],[out+'/PASS.json'])
        print(scale,flush=True)
