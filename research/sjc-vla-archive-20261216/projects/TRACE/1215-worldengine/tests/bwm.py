import torch,sys,json
from pathlib import Path
from omegaconf import OmegaConf
we=Path('original/WorldEngine').resolve()
sys.path.insert(0,str(we/'projects/BWM/scripts/generation_general'))
from pipeline_w_opt import setup_model_and_feature_builder
cfg=OmegaConf.load(we/'projects/BWM/configs/default.yaml')
cfg.checkpoint=str(we.parent/'data/alg_engine/ckpts/nuplan.ckpt')
model, fb=setup_model_and_feature_builder(cfg)
model.eval()
info=dict(state='strict_load',params=sum(x.numel() for x in model.parameters()),device=str(next(model.parameters()).device),features=type(fb).__name__)
print(info);Path('receipts/bwm-load.json').write_text(json.dumps(info))
