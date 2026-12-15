"""Several independent F/H fits inside one node task, one process per visible GPU."""
from b13_common import *
import argparse
def main(a):
 check_code();configs=read(a.manifest)['configs'];devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)>=len(configs);out=ROOT/'stage1_workflow/score_packs'/a.name;out.mkdir(parents=True,exist_ok=True);children=[]
 for j,config in enumerate(configs):
  cfg=read(config);assert read(ROOT/f'stage1_workflow/predictions/{cfg["name"]}/formal/COMPLETE.json')['scenes']==115434;log=(out/(cfg['name']+'.log')).open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).parent/'b13_v1_score.py'),'--config',config],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j]),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,cfg['name']))
 failed=[]
 for child,log,name in children:
  rc=child.wait();log.close()
  if rc:failed.append(dict(name=name,returncode=rc))
 assert not failed,failed
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_V1_PACKED_SCORERS',time=stamp(),models=[r[2] for r in children],one_training_process_per_GPU=True),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--name',required=True);main(p.parse_args())
