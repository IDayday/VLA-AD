"""Resolve the frozen DSW concurrency, then run a true sixteen-device cold task."""
from b22_common_v1 import *
import argparse,subprocess
def main(a):
    proof=read(ROOT/'acceptance/COLD_CONCURRENCY_DSW_V1.json');assert proof['status']=='PASS_B22_ACTUAL_RAW_2_3_4_SINGLE_CARD'
    procs=proof['selected_processes'];assert procs in [2,3,4]
    cmd=[sys.executable,'-u','-B',str(ROOT/'code/b22_cold_pool_v2.py'),'pool','--group',a.group,'--scope',a.scope,'--processes',str(procs)]
    subprocess.run(cmd,check=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',required=True);p.add_argument('--scope',default='formal');main(p.parse_args())
