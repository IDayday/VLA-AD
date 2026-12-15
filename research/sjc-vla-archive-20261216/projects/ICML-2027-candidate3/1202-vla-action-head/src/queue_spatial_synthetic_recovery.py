"""Recover immutable queue dependencies after diagnosing a production/fixture batch-shape difference."""
from queue_credit_deploy import task
from queue_job import ROOT
from residual_panel import read

if __name__=='__main__':
    verified='cache/spatial-synthetic-v1/production-shape-dsw/PASS.json'
    code=['src/spatial_synthetic_parity.py','src/spatial_synthetic_features.py','src/policy_credit_features.py','src/on_node.sh']
    proof=read(ROOT/'cache/spatial-synthetic-v1/tier-00/PASS.json')
    if proof['production_parity_rows']!=32 or proof['maximum_base_error']>1e-6:raise ValueError('First tier failed DSW replay')
    before=None;pack=[]
    for i in range(5):
        fp=f'c3-1202-spatial-synthetic-features-{i:02d}-r2'
        task(fp,0 if i==0 else 16,8 if i==0 else 68,30 if i==0 else 240,9 if i==0 else 12,
             ['python','-B','-u','src/spatial_synthetic_parity.py','--tier',str(i)]+(['--launch'] if i else []),
             code,[before] if before else [],[verified])
        before=fp
        native=f'c3-1202-spatial-synthetic-native-{i:02d}-r2'
        task(native,0,56,195,9 if i==0 else 12,['python','-B','-u','src/spatial_synthetic_native.py','--tier',str(i),'--workers','48'],
             ['src/spatial_synthetic_native.py','src/clean_bank_score.py','src/simscale_metrics.py','src/on_node.sh'],[fp],
             ['cache/spatial-synthetic-v1/native-fixture/PASS.json',f'cache/spatial-synthetic-v1/tier-{i:02d}/PASS.json'])
        packed=f'c3-1202-spatial-synthetic-pack-{i:02d}-r2'
        task(packed,0,6,27,9 if i==0 else 12,['python','-B','src/spatial_synthetic_pack.py','--tier',str(i)],
             ['src/spatial_synthetic_pack.py','src/spatial_synthetic_panel.py','src/on_node.sh'],
             [native],[f'cache/spatial-synthetic-v1/native-{i:02d}/PASS.json','cache/spatial-synthetic-v1/packed-fixture/PASS.json'])
        pack.append(packed)
    for scale in ('small','full'):
        base=pack[:1] if scale=='small' else pack
        for credit in ('noec','joint'):
            task(f'c3-1202-spatial-synthetic-fit-{scale}-{credit}-r2',16,62,238,10 if scale=='small' else 12,
                ['python','-B','-u','src/spatial_synthetic_train.py','--scale',scale,'--credit',credit,'--out',f'runs/spatial-synthetic-fit-{scale}-{credit}-v1'],
                ['src/spatial_synthetic_train.py','src/policy_credit_train.py','notes/spatial-synthetic-fit.md','src/on_node.sh'],
                ['c3-1202-spatial-synthetic-fit-gate-v1',*base,'c3-1202-policy-credit-join-v1'],['runs/spatial-synthetic-fit-gate/DSW-PARITY.json'])
    print('paired nested 5-tier recovery chain registered',flush=True)
