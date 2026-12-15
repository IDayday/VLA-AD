"""Bind prior reconstruction and current scores separately and release a common validation-selected weight."""
from queue_credit_deploy import task

if __name__=='__main__':
    for split in ('TUNE-dev','TUNE-confirmation','TEST','NAVHARD'):
        k='c3-1202-combined-credit-'+split.lower()
        dev=split=='TUNE-dev'
        feat='c3-1202-policy-credit-feature-dev-v1' if dev else 'c3-1202-credit-real-'+split.lower()+'-features-v1'
        mask='c3-1202-credit-inertia-strict-ec-dev-v1' if dev else 'c3-1202-credit-inertia-'+split.lower()+'-proposals-v1'
        path='cache/credit_inertia/'+('' if dev else 'formal/')+split+'/strict-ec/PASS.json'
        ready=f'cache/credit-action-scores-v1/{split}/PASS.json'
        code=['src/credit_action_scores.py','src/policy_credit_train.py','notes/credit-with-history-contract.md','src/on_node.sh']
        logits=task(k+'-scores-v1',16,42,160,9 if dev else 10,['python','-B','-u','src/credit_action_scores.py','--split',split]+(['--check'] if dev else []),
                  code,[feat,'c3-1202-policy-credit-val-v1'],['runs/credit-action-scores-dsw/rank-00.json'])
        wait=[logits,mask]+([] if dev else ['c3-1202-combined-credit-dev-select-v1'])
        comb=task(k+'-predict-v1',0,8,55,9 if dev else 10,['python','-B','-u','src/credit_history_combine.py','--split',split],
             ['src/credit_history_combine.py','src/credit_action_scores.py','notes/credit-with-history-contract.md','src/on_node.sh'],
             wait,[ready,path])
        args=['python','-B','-u','src/eval_run.py','--split',split.split('-')[0],'--predictions',f'runs/credit-history-v1/{split}/policies.json',
              '--out',f'evidence/native/credit-history-v1/{split}','--workers','27','--shards','2']
        if split=='NAVHARD':args+=['--versions','v2.2']
        if split.startswith('TUNE-'):args+=['--panel','evidence/native/tune-panels/'+split.split('-')[1]+'.json']
        native=task(k+'-native-v1',0,59,215,9 if dev else 11,args,['src/eval_run.py','src/native/score_many.py','src/on_node.sh'],
             [comb],[f'runs/credit-history-v1/{split}/PASS.json'])
        if dev:
            task('c3-1202-combined-credit-dev-select-v1',0,8,42,9,['python','-B','-u','src/credit_history_select.py'],
                 ['src/credit_history_select.py','src/credit_inertia_select.py','notes/credit-with-history-contract.md','src/on_node.sh'],[native])
        print(split,flush=True)
