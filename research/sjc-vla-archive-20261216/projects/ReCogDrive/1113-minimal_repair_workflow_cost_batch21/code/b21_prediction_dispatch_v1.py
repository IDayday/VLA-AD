"""Formal summary generation only with the actual16-validated concurrency."""
from b21_common_v1 import *
import argparse,subprocess


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--population',choices=['TRAIN_TUNE','TEST'],default='TRAIN_TUNE');p.add_argument('--conditions',default='');a=p.parse_args()
    proof=read(ROOT/'engineering/PREDICTION_REAL16_V1.json');assert proof['status']=='PASS_B21_A_ONLY_ACTUAL16_PREDICTION_AND_PARITY'
    cmd=[sys.executable,'-u','-B',str(ROOT/'code/b21_prediction_v1.py'),'pool','--config',a.config,
        '--population',a.population,'--processes',str(proof['selected_processes_per_GPU'])]
    if a.conditions:cmd+=['--conditions',a.conditions]
    subprocess.run(cmd,check=True)
