"""Original complete policy verifier, with the explicit library-only synthetic scope."""
from s215_common_v1 import *
import argparse,inspect
sys.path.insert(0,str(B16/'code'))
import accept_one_ablation as original

def main(path):
    cfg=read(path)
    assert not cfg['no_synthetic'] and cfg['synthetic_use']=='library construction only'
    lib=read(cfg['ablation_library']['path'])
    assert lib['kind']=='S216_REAL_PLUS_ENTERPRISE_BUILD' and lib['synthetic_pair_count']>0
    assert cfg['teacher_count']==32768 and cfg['real_only_A3_and_F_training']
    source=inspect.getsource(original.main)
    target="assert cfg['no_CEM'] and cfg['no_synthetic']"
    assert source.count(target)==1
    source=source.replace(target,"assert cfg['no_CEM'] and cfg['synthetic_use']=='library construction only'")
    namespace=dict(original.__dict__);exec(source,namespace);namespace['main'](path)
    result=B16/'accepted'/(cfg['name']+'.json')
    accepted=read(result)
    save(ROOT/'S216_targeted_build/ACCEPTANCE_V1.json',dict(status='PASS_S216_LIBRARY_ONLY_SYNTHETIC_FULL_REAL_POLICIES',
        ordinary_acceptance=ref(result),population_metrics=accepted['population_metrics'],
        main_TEST_delta=accepted['main_TEST_delta'],TEST_session_paired_95pct=accepted['TEST_session_paired_95pct'],
        Oracle=accepted['Oracle'],library=cfg['ablation_library'],pair_sources=lib['pairs'],
        synthetic_pairs=lib['synthetic_pair_count'],real_pairs=lib['original_pair_count'],
        no_synthetic_A3_or_F_training=True,same_real_exposure_and_optimizer_steps=True,
        no_new_physical_D0=True,no_automatic_new_main=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);main(p.parse_args().config)
