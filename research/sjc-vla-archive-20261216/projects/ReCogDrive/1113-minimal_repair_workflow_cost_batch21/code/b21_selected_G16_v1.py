"""True16 selected-branch inference and official raw feedback acceptance."""
from b21_common_v1 import *
import subprocess


def main():
    assert read(ROOT/'engineering/SELECTED_COUPLED_POLICY_DSW_V1.json')['status']=='PASS_B21_DEDUP_SELECTED_G_AND_OFFICIAL_MIXED_EC'
    cfg=ROOT/'configs/F_DSW_INTEGRATION_V1.json';c=read(cfg);workflow=Path(c['workflow_root'])
    choice=workflow/'F_choices/TUNE/engineering_DSW_reference16_v1/COMPLETE.json'
    subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b21_selected_G_policy_v2.py'),'pool',
        '--config',str(cfg),'--choices',str(choice),'--population','TUNE',
        '--library',str(ROOT/'G1_FULL_REFERENCE/library/v1/COMPLETE.json'),
        '--conditions',str(ROOT/'shared_prefix/raw_v2/COMPLETE.json'),
        '--processes','4','--limit','64','--engineering','--tag','actual16_v1'],check=True)
    root=workflow/'selected_G_policy/TUNE/engineering_actual16_v1';actual=read(root/'COMPLETE.json')
    assert actual['scenes']==64 and actual['cost']['devices']==16 and actual['cost']['processes_per_GPU']==4
    from b21_selected_policy_parity_v1 import validate
    proof=validate(root);assert proof['scenes']==64
    save(ROOT/'engineering/SELECTED_G_REAL16_V1.json',dict(status='PASS_B21_ACTUAL16_ONLY_SELECTED_G5_AND_RAW_FEEDBACK',
        time=stamp(),actual=ref(root/'COMPLETE.json'),parity=proof,no_TUNE_or_TEST_all_candidate_feedback_created=True,
        no_synthetic_or_new_optimizer=True,not_formal_performance=True))
    print('B21_SELECTED_G_ACTUAL16_PASS',proof,flush=True)


if __name__=='__main__':main()
