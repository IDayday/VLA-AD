"""Hold no GPU while waiting; branch only on the predeclared official baseline."""
from ob_common_v1 import *
import subprocess


def child(name,args,logname):
 with (ROOT/'logs'/logname).open('x') as stream:
  subprocess.run([sys.executable,'-u','-B',str(ROOT/'code'/name),*args],stdout=stream,stderr=subprocess.STDOUT,
   env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1'),check=True)


def main():
 folder=ROOT/'resources/conditional_DSW_watch_v1';folder.mkdir(parents=True,exist_ok=True)
 while not (ROOT/'acceptance/OFFICIAL_BASELINE_V1.json').exists():
  save(folder/'LIVE.json',dict(status='WAIT_OFFICIAL_BASELINE_NO_GPU_HELD',time=stamp(),pid=os.getpid()),replace=True);time.sleep(10)
 proof=read(ROOT/'acceptance/OFFICIAL_BASELINE_V1.json');assert proof['status'].startswith('PASS')
 print('B21_S3_OFFICIAL_DECISION',proof['primary']['P50_ms'],proof['reused_main_minus_official_P50_ms'],flush=True)
 kind='graph' if proof['new_optimization_needed'] else 'reference'
 if kind=='graph':child('ob_main_graph_v1.py',[],'DSW_MAIN_GRAPH_V1.log')
 child('ob_full_test_v1.py',['DSW','--kind',kind],'DSW_FULL_TEST_STAGE_'+kind.upper()+'_V1.log')
 save(folder/'COMPLETE.json',dict(status='PASS_S3_SELECTED_ENGINEERING_BRANCH_DSW_READY',time=stamp(),kind=kind,baseline=ref(ROOT/'acceptance/OFFICIAL_BASELINE_V1.json'),
  no_optimization_if_already_within_25_ms=True,no_GPU_held_during_file_wait=True))
 print('B21_S3_DSW_CONDITIONAL_BRANCH_READY',kind,flush=True)


if __name__=='__main__':main()
