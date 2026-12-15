"""Check production launchers and metric collection on sixteen actual devices."""
from b21_common_v1 import *
import subprocess


def main():
    assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))==16
    assert read(ROOT/'engineering/TRAINING_COUNTER_REAL16_V1.json')['status']=='PASS_B21_TRUE16_A_F_GRADIENT_PARITY_AND_LOW_COUNTER_OVERHEAD'
    specs=[('A','b21_A_job_v3.py','A_WRAPPER_TRUE16_V1.json','true16'),
        ('F','b21_F_job_v2.py','F_DSW_INTEGRATION_V1.json','true16')]
    rows=[]
    for kind,script,config,scope in specs:
        path=ROOT/'configs'/config;cfg=read(path)
        subprocess.run([sys.executable,'-u','-B',str(ROOT/'code'/script),'--config',str(path),
            '--scope',scope,'--steps','1'],check=True)
        location=Path(cfg['workflow_root'])/('runs' if kind=='A' else 'scorers')/cfg['name']/scope
        proof=read(location/'B21_COST_AND_COURSE_ACCEPTANCE.json')
        assert proof['engineering_only'] and proof['world']==16 and proof['global_optimizer_updates']==4
        assert proof['valid_scene_exposures']==(128 if kind=='A' else 256)
        assert proof['all_rank_end_epoch_weights_equal'] if kind=='A' else proof['all_rank_E0_E4_weights_equal']
        rows.append(dict(kind=kind,cost=ref(location/'B21_COST_AND_COURSE_ACCEPTANCE.json'),
            source='engineering identity fixture only; never used for group formal training'))
    save(ROOT/'engineering/A_F_PRODUCTION_WRAPPER_REAL16_V1.json',dict(
        status='PASS_B21_REAL16_A_F_PRODUCTION_WRAPPER_AND_METRICS',time=stamp(),rows=rows,
        real_GPUs=16,one_training_process_per_GPU=True,formal_group_weights_not_created=True,
        old_fixtures_not_allowed_as_formal_group_targets=True))
    print('B21_A_F_PRODUCTION_WRAPPER_TRUE16_PASS',flush=True)


if __name__=='__main__':main()
