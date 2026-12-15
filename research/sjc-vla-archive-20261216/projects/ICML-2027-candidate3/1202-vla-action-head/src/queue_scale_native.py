from queue_credit_deploy import task

if __name__=='__main__':
    base='c3-1202-scale-onpolicy'
    obs=['src/scale_native_inputs.py','src/scale_native_panel.py','src/policy_credit_features.py','src/policy_credit_native.py',
         'src/policy_credit_learning_data.py','src/on_node.sh','notes/native-exposure-scale.md']
    ft=task(base+'-features-v1',16,56,220,10,['python','-B','-u','src/scale_native_inputs.py','features'],obs,
            status=['cache/scale-native-v1/fixture/PASS.json'])
    targets=[]
    for v in ('v1.1','v2.2'):
        targets.append(task(base+'-native-'+v.replace('.',''),0,59,216,11,['python','-B','-u','src/scale_native_inputs.py','native',
                     '--workers','50','--version',v],obs,[ft],['cache/scale-native-v1/native-fixture/'+v+'/PASS.json']))
    join=task(base+'-join-v1',0,35,120,10,['python','-B','-u','src/scale_native_inputs.py','join','--workers','29'],obs,targets)
    code=['src/scale_native_train.py','src/policy_credit_train.py','notes/native-exposure-scale.md','src/on_node.sh']
    gate=task(base+'-gate-v1',16,42,144,9,['bash','src/scale_native_gate.sh'],[*code,'src/scale_native_gate.sh'],
              status=['runs/scale-native-dsw/v2-s1202/PASS.json'])
    for scale in ('small','full'):
        k=base+'-'+scale
        run=task(k+'-fit-v1',16,62,235,11,['python','-B','-u','src/scale_native_train.py','--scale',scale,'--out',f'runs/scale-native-{scale}-v1'],
                 code,[gate]+([join] if scale=='full' else []),['runs/scale-native-gate/DSW-PARITY.json'])
        selection=task(k+'-select-v1',0,8,38,10,['python','-B','src/scale_native_assess.py','--scale',scale,'select'],
                      [*code,'src/scale_native_assess.py'],[run])
        task(k+'-hold-v1',0,8,38,10,['python','-B','src/scale_native_assess.py','--scale',scale,'hold'],[*code,'src/scale_native_assess.py'],[selection])
        for split in ['TUNE-dev','TUNE-confirmation','NAVHARD','TEST']:
            prefix=k+'-'+split.lower();dest=f'runs/scale-native-{scale}-deploy-v1/{split}'
            prior='c3-1202-policy-credit-feature-dev-v1' if split=='TUNE-dev' else 'c3-1202-credit-real-'+split.lower()+'-features-v1'
            infer=task(prefix+'-infer-v1',16,42,175,11,['python','-B','-u','src/readout_deploy.py','--split',split,
                '--registration',f'evidence/scale-native-{scale}-v1/selection.json','--prefix','scaled','--out',dest],
                [*code,'src/readout_deploy.py'],[selection,prior],['runs/readout-deploy-dsw/PASS.json'])
            args=['python','-B','-u','src/eval_run.py','--split',split.split('-')[0],'--predictions',dest+'/policies.json',
                  '--out',f'evidence/native/scale-native-{scale}-v1/{split}','--workers','27','--shards','2']
            if split=='NAVHARD':args+=['--versions','v2.2']
            if split.startswith('TUNE-'):args+=['--panel','evidence/native/tune-panels/'+split.split('-')[1]+'.json']
            task(prefix+'-native-v1',0,59,209,12,args,['src/eval_run.py','src/native/score_many.py','src/on_node.sh'],[infer],[dest+'/PASS.json'])
        print(scale,flush=True)
