import os
import sys,json
from pathlib import Path
D=Path(__file__).resolve().parents[1]
Q=Path(os.environ['RECOVERY_ROOT'])
sys.path.insert(0,str(Q/'commands'))
import pose_transfer_review as p
p.C=D/'records/pose'
p.C.mkdir(exist_ok=True)
def read(f):return json.loads(f.read_text())
a=D/'output'
for root in a.glob('*/navhard_5912'):
 side=root/'official/paired_sources.json'
 if side.exists() and not (root/'plan.json').exists():
  pairing=read(side)['pairing']
  assert isinstance(pairing,str) and Path(pairing).samefile(read(Q/'experiments/p6_dose_b1_1215/navhard_5912/plan.json')['pairing'])
  (root/'plan.json').write_text(json.dumps(dict(pairing=pairing,source='recovered from executed paired evaluator receipt')))
for k in ('il_target','rl_target','il_b1goal','b1path_ilpace','ilpath_b1pace','il_direct','il_intent','il_upstream','pace_constant','pace_mix','pace_normal','B1','rl_single'):
 base=a/('rl_single' if k=='rl_target' else 'il_single')
 r=p.review(base,(a/k if k!='B1' else p.B),'sgdrive_'+k)
 if not r:continue
 print(k,{s:round(v,2) for s,v in r['contributions']['combined'].items()},[round(r['strata'][s]['method'],2) for s in ('near_logged_pose','large_lateral_or_yaw')])

if (a/'pace_mix/navhard_5912/score_complete.json').exists():
 r=p.review(a/'pace_normal',a/'pace_mix','sgdrive_mix_over_normal')
 if r:print('mix_over_normal',r['contributions']['combined'])
