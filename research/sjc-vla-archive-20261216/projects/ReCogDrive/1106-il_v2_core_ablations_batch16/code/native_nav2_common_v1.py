"""Official Nav2 checkpoint and read-only candidate feedback, private outputs."""
from pathlib import Path
import os,sys,json,time,hashlib,datetime,uuid
R=Path(__file__).resolve().parents[1];W=R.parent;D=R/'native_nav2_v1'
sys.path.insert(0,str(R/'frozen/train_v1'))
from b13_common import environment as legacy_environment,read,sha,ref,atomic
KEYS=['no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound','ego_progress','driving_direction_compliance','comfort']
CAMERAS=['CAM_F0','CAM_B0','CAM_L0','CAM_R0']
def setup(label):
    legacy_environment('native_nav2_v1/'+label,'drivor');os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
def progress(done,total,phase):
    if os.getenv('COMPUTE_POOL_RUN_DIR'):
        sys.path.insert(0,'/mnt/workspace/compute-pool');from poollib.monitor import progress as emit;emit(done,total,phase)
def load_native():
    import torch
    from omegaconf import OmegaConf
    from navsim.agents.drivoR.drivor_model import DrivoRModel
    checkpoint=read(R/'resources/OFFICIAL_NAV2_CHECKPOINT_V1.json');assert sha(checkpoint['weights']['path'])==checkpoint['weights']['sha256']
    cfg=OmegaConf.load('/mnt/yehr_workspace/DrivoR/navsim/planning/script/config/common/agent/drivoR.yaml').config
    cfg.image_backbone.model_weights='/mnt/yehr_workspace/DrivoR/weights/vit_small_patch14_reg4_dinov2.lvd142m/model.safetensors';cfg.lidar_backbone.model_weights=cfg.image_backbone.model_weights
    cfg.image_backbone.focus_front_cam=False
    for key,value in dict(noc=10,dac=13,ddc=6,ttc=14,ep=15,comfort=2).items():cfg[key]=value
    model=DrivoRModel(cfg);state=torch.load(checkpoint['weights']['path'],map_location='cpu',weights_only=False)['state_dict'];model.load_state_dict({k.removeprefix('agent._drivor_model.'):v for k,v in state.items()},strict=True)
    assert model.scene_embeds.shape[1]==4 and cfg.full_history_status is False
    parts=torch.nn.ModuleDict(dict(position=model.pos_embed,attention=model.scorer_attention,heads=model.scorer.pred_score,ego=model.hist_encoding))
    visual=model.image_backbone;scene=model.scene_embeds;del model,state
    return parts,visual,scene,tuple(cfg.image_size),checkpoint
def normalized_images(paths,size):
    import numpy as np
    from PIL import Image
    values=[]
    for name in paths:
        with Image.open(name) as im:im=im.convert('RGB').resize(size);x=np.asarray(im,dtype=np.float32)/255.
        values.append(np.transpose((x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32),(2,0,1)))
    return np.stack(values)
def official_proxy(logits):
    # This is the literal published forward rule, without trainable calibration.
    p=logits.sigmoid();return 10*p[...,0].log()+13*p[...,1].log()+6*p[...,4].log()+(14*p[...,2]+15*p[...,3]+2*p[...,5]).log()
def score(parts,scene,ego,plans):
    import torch
    q=parts['position'](plans.flatten(-2));h=parts['attention'](q,scene)+parts['ego'](ego)[:,None]
    logits=torch.stack([parts['heads'][k](h).squeeze(-1) for k in KEYS],-1)
    return official_proxy(logits),logits
