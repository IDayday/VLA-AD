from queue_credit_deploy import task
from queue_job import ROOT

if __name__=='__main__':
    code=['src/spatial_synthetic_train.py','src/policy_credit_train.py','src/on_node.sh','notes/spatial-synthetic-fit.md']
    gate=task('c3-1202-spatial-synthetic-fit-gate-v1',16,42,135,9,['bash','src/spatial_synthetic_gate.sh'],
         [*code,'src/spatial_synthetic_gate.sh'],status=['runs/spatial-synthetic-fit-dsw/synthetic_both-s1202/PASS.json'])
    packed=[]
    for i in range(5):
        path=f'cache/spatial-synthetic-v1/native-{i:02d}/PASS.json'
        key=f'c3-1202-spatial-synthetic-pack-{i:02d}-v1'
        packed.append(task(key,0,6,27,10 if i==0 else 12,['python','-B','src/spatial_synthetic_pack.py','--tier',str(i)],
           ['src/spatial_synthetic_pack.py','src/spatial_synthetic_panel.py','notes/spatial-synthetic-fit.md','src/on_node.sh'],
           [f'c3-1202-spatial-synthetic-native-{i:02d}-v1'],[path,'cache/spatial-synthetic-v1/packed-fixture/PASS.json']))
    for scale in ('small','full'):
        before=packed[:1] if scale=='small' else packed
        for credit in ('noec','joint'):
            key=f'c3-1202-spatial-synthetic-fit-{scale}-{credit}-v1'
            task(key,16,62,238,10 if scale=='small' else 12,['python','-B','-u','src/spatial_synthetic_train.py',
                 '--scale',scale,'--credit',credit,'--out',f'runs/spatial-synthetic-fit-{scale}-{credit}-v1'],
                 code,[gate,*before,'c3-1202-policy-credit-join-v1'],['runs/spatial-synthetic-fit-gate/DSW-PARITY.json'])
    print('nested paired fit grid registered',flush=True)
