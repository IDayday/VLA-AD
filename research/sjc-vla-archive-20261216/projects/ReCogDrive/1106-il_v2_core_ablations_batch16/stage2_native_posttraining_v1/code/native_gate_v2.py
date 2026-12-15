from native_common_v1 import *
import argparse
def main(kind,scope,steps):
    exp='S220' if kind=='SFT' else 'S223';run=ROOT/'runs'/exp/scope/'segment00';d=read(run/'COMPLETE.json')
    assert d['engineering_only'] and d['world']==16 and d['all_rank_weights_equal'] and d['actual_updates']==steps
    rows=[read(run/f'rank{i:02d}_FIRST_UPDATE.json') for i in range(16)]
    assert all(r['gradient']>0 and r['projector_gradient']>0 and r['actual_update'] for r in rows)
    final=[read(run/f'rank{i:02d}_FINAL.json') for i in range(16)]
    assert len({r['physical_device'] for r in final})==16 and len({r['digest'] for r in final})==1
    if kind=='GRPO':assert any(r['reward_SD']>1e-6 for r in rows)
    save(ROOT/f'acceptance/REAL16_{kind}_{scope}_V1.json',dict(status='PASS_NATIVE_'+kind+'_ACTUAL16',training_seed=SEED,all16_physical_devices=True,
      positive_projector_gradients_all_ranks=True,rank_weights_identical=True,actual_updates=steps,source=ref(run/'COMPLETE.json'),engineering_only=True))
    print('NATIVE_ACTUAL16_GATE_PASS',kind,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['SFT','GRPO']);p.add_argument('--scope',required=True);p.add_argument('--steps',type=int,default=20);a=p.parse_args();main(a.kind,a.scope,a.steps)
