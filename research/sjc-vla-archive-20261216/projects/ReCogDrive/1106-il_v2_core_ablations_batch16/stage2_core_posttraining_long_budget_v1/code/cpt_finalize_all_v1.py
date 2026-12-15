"""CPU closeout after all four full courses and both B21 reports are accepted."""
from cpt_common_v1 import *
import subprocess


def invoke(name,*args):
    subprocess.run([sys.executable,'-u','-B',str(ROOT/'code'/name),*args],check=True)


def main():
    ready=read(ROOT/'resources/finish_watch/COMPLETE.json')
    assert ready['status']=='ALL_FOUR_COURSES_AND_FULL_RESULTS_READY_NOT_FINAL_ACCEPTANCE'
    for exp in ['S248','S249','S250','S251']:
        for output,script in [('OUTCOMES_V1.json','cpt_outcomes_v1.py'),
            ('COSTS_V1.json','cpt_costs_v1.py'),('TRAINING_METRICS_V1.json','cpt_training_metrics_v1.py')]:
            path=ROOT/'analysis'/exp/output
            if path.exists():
                assert read(path)['status'].startswith('PASS')
            else:invoke(script,'--experiment',exp)
    for name in ['cpt_science_audit_v1.py','cpt_report_stage_v1.py','cpt_report_closeout_v1.py']:
        invoke(name)


if __name__=='__main__':main()
