"""CPU parameter audit against the exact BF16-rounded released initialization."""
import argparse
import json
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
from train_recovery import ROOT, FPDDriveModel, load_checkpoint, OmegaConf, torch, group

def main():
 p=argparse.ArgumentParser();p.add_argument('sanity_root',type=Path);args=p.parse_args()
 torch.set_num_threads(4)
 cfg=OmegaConf.load(ROOT/'repos/FPD-Drive/configs/inference/pro_v2.yaml')
 cfg.evaluation.source='research_manifest'
 cfg.model.config.image_backbone.model_weights=str(ROOT/'checkpoints/dinov2/model.safetensors')
 model=FPDDriveModel(cfg);load_checkpoint(model,ROOT/'checkpoints/fpd/pro_v2.pt')
 originals={n:p.detach().to(torch.bfloat16).float() for n,p in model.named_parameters()}
 reports=[];common_pairs=None;sampler_state=None
 for name in ['nominal_GS','recovery_GS','recovery_G','recovery_S']:
  directory=args.sanity_root/name
  summary=json.loads((directory/'summary.json').read_text())
  assert summary['status']=='passed' and summary['optimizer_updates']==3 and summary['native_initialization_parity']
  state=torch.load(directory/'checkpoint.pt',map_location='cpu',weights_only=False)
  arm=state['training_config']['arm'];frozen=[];changed=[];unchanged_active=[]
  for n,initial in originals.items():
   current=state['state_dict'][n];assert torch.isfinite(current).all()
   equal=torch.equal(current,initial)
   if group(n) not in arm:
    assert equal,f'Frozen parameter changed: {name} {n}'
    frozen.append(n)
   elif equal:unchanged_active.append(n)
   else:changed.append(n)
  assert changed and all(summary['peak_gradient_norm_by_group'][g]>0 for g in arm)
  if common_pairs is None:common_pairs=state['pair_ids'];sampler_state=state['sampler_state']
  assert state['pair_ids']==common_pairs and torch.equal(state['sampler_state'],sampler_state)
  reports.append({'arm':name,'frozen_parameters_exactly_unchanged':len(frozen),
                  'changed_active_parameter_tensors':len(changed),'unchanged_active_parameter_names':unchanged_active,
                  'pair_count':len(state['pair_ids']),'same_sampler_exposure':True,
                  'gradient_norms':summary['peak_gradient_norm_by_group'],
                  'max_parameter_changes':summary['max_parameter_change_by_group'],
                  'peak_allocated_bytes':summary['peak_allocated_bytes']})
 report={'status':'passed','arms':reports,'gpu_hours':0,'scope':'Three optimizer updates; no performance claim'}
 (args.sanity_root/'PARAMETER_AUDIT.json').write_text(json.dumps(report,indent=2))
 print(json.dumps({k:v for k,v in report.items() if k!='arms'}));print([(x['arm'],x['changed_active_parameter_tensors']) for x in reports])

if __name__=='__main__':main()
