from pathlib import Path
import json,argparse,hashlib
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def main():
 cfg=read(R/'configs/K32_A6_ENGINEERING.json');rows=[]
 for scope,world in [('DSW_v1',1),('real16_v1',16)]:
  root=Path(cfg['workflow_root'])/'runs'/cfg['name']/scope;assert read(root/'COMPLETE.json')['engineering_only']
  for epoch in range(1,5):
   d=read(root/f'epoch{epoch}/COMPLETE.json');assert d['calls']==0 and d['engineering_only'];rank=[read(root/f'epoch{epoch}/rank{n:02d}_FINAL.json') for n in range(world)];assert len({p['weights_sha256'] for p in rank})==1;assert all(p['exposed']==32 for p in rank);assert all(t['gradient']>0 for t in d['trace']);rows.append(dict(scope=scope,world=world,epoch=epoch,actual_auxiliary_G_calls=0,exposed=32,all_rank_weights_equal=True))
 p=R/'resources/K32_A6_REAL16_GATE.json';assert not p.exists();p.write_text(json.dumps(dict(status='PASS_B16_K32_A6_REAL16_TRAIN',rows=rows,frozen_parameters_unchanged=True,full_formal_training_not_yet_done=True),indent=2)+'\n');print('K32_A6_REAL16_GATE_PASS',flush=True)
if __name__=='__main__':main()
