"""Independent 16-rank coverage and actual-update gate, no queue changes."""
from vp_common_v2 import *
import argparse
def main(exp,scope):
    source=ROOT/'runs'/exp/scope/'segment00/COMPLETE.json';d=read(source)
    assert d['engineering_only'] and d['world']==16 and d['steps']==2
    folder=source.parent
    e0=[read(folder/f'rank{j:02d}_E0.json') for j in range(16)]
    assert max(v['hidden_error'] for v in e0)<1e-4 and max(v['trajectory_error'] for v in e0)<2e-4
    finals=d['rank_statistics'];assert len(finals)==16 and len({v['actor_digest'] for v in finals})==1
    assert all(v['actual_updates']==2 and v['exposure']['total']==d['config']['global_batch']//16*2 for v in finals)
    assert d['trace'] and all(v['gradient']>0 and v['language_gradient']>0 for v in d['trace'])
    save(ROOT/'acceptance'/f'{exp}_REAL16_V2.json',dict(status='PASS_VLM_ACTUAL16_ENGINEERING',experiment=exp,source=ref(source),all_rank_weights_equal=True,all_rank_E0=e0,world=16,actual_updates=2,engineering_only=True))
    print('VLM_REAL16_GATE_PASS',exp,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--experiment',required=True);p.add_argument('--scope',default='real16_v2');a=p.parse_args();main(a.experiment,a.scope)
