from dispatch import submit,A,B
E='src/edge_evening/';R='runtime/edge-physical-proposals/';ev=E+'physical_eval.py'
code=[E+x for x in ('physical_eval.py','physical_deploy.py','physical.py','dense_eval.py','compact_eval.py','credible_ties.py','capture.py','menu.py','official.py')]
if __name__=='__main__':
    for split,node in (('design',A),('confirm',B),('TEST',A),('NAVHARD',B)):
        tag=split.lower();source=('runtime/edge-dense-opportunity/' if split=='design' else 'runtime/edge-credible-ties/')+'cohorts/'+split+'/complete.json'
        prereq=[source,R+'trained/complete.json']+([] if split=='design' else [R+'frozen-policy.json'])
        internal=split in ('design','confirm');d=R+('evaluations' if internal else 'official')+'/'+split+'/'
        submit('physical-'+tag+'-commands',node,0,10,44,-31,prereq,code,[ev,'predict',split])
        versions=('v1','v2') if split!='NAVHARD' else ('navhard',)
        for v in versions:
            target=A if v=='v1' or v=='navhard' else B;priority=-27 if internal else -26
            submit('physical-'+tag+'-'+v,target,0,36,163,priority,[d+'exports.json'],code,[ev,'panel' if internal else 'score',split,'--protocol',v])
        if split=='design' or not internal:
            submit('physical-'+tag+'-accept',node,0,7,27,-31,[d+v+'-verified.json' for v in versions],code,[ev,'choose' if internal else 'stats',split])
