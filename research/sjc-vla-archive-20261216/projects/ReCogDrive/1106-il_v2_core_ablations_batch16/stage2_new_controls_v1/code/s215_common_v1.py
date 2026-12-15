"""Isolated native Nav2 generation / official v2 metric setup and private IO."""
from pathlib import Path
import datetime,errno,hashlib,json,os,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent;W=B16.parent
OUT=ROOT/'S215_native_DrivoR_Nav2';NV=W/'1102-navsim_v2_epdms_evaluation'
DR=Path('/mnt/yehr_workspace/DrivoR');V2=NV/'vendor/navsim_v2'

def read(p):
    for i in range(8):
        try:return json.loads(Path(p).read_text())
        except (OSError,json.JSONDecodeError):
            if i==7:raise
            time.sleep(min(3,.2*2**i))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()
def ref(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def save(p,d):
    p=Path(p);assert p.resolve().is_relative_to(ROOT.resolve())
    p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists(),p
    q=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
    q.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');os.link(q,p);q.unlink()
def setup(label,mode):
    sys.dont_write_bytecode=True
    for key in ['HF_HOME','HF_MODULES_CACHE','TRANSFORMERS_CACHE','TORCH_HOME','XDG_CACHE_HOME','MPLCONFIGDIR','NUMBA_CACHE_DIR','TORCH_EXTENSIONS_DIR','TMPDIR']:
        p=OUT/'runtime'/label/key;p.mkdir(parents=True,exist_ok=True);os.environ[key]=str(p)
    for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
    os.environ.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        NUPLAN_MAPS_ROOT='/mnt/data/navsim/maps',NUPLAN_MAP_VERSION='nuplan-maps-v1.0',
        NAVSIM_DEVKIT_ROOT=str(V2),NAVSIM_EXP_ROOT=str(OUT/'runtime/exp'),OPENSCENE_DATA_ROOT='/mnt/data/navsim')
    import tempfile;tempfile.tempdir=os.environ['TMPDIR']
    if mode=='native':sys.path[:0]=[str(DR),str(DR/'nuplan-devkit')]
    else:
        assert mode=='metric'
        sys.path[:0]=[str(V2),str(NV/'frozen_code/r031'),str(DR/'nuplan-devkit')]

def load_native():
    import torch
    from omegaconf import OmegaConf
    from navsim.agents.drivoR.drivor_model import DrivoRModel
    checkpoint=read(B16/'resources/OFFICIAL_NAV2_CHECKPOINT_V1.json')
    assert sha(checkpoint['weights']['path'])==checkpoint['weights']['sha256']
    cfg=OmegaConf.load(DR/'navsim/planning/script/config/common/agent/drivoR.yaml').config
    cfg.image_backbone.model_weights=str(DR/'weights/vit_small_patch14_reg4_dinov2.lvd142m/model.safetensors')
    cfg.lidar_backbone.model_weights=cfg.image_backbone.model_weights;cfg.image_backbone.focus_front_cam=False
    for key,value in dict(noc=10,dac=13,ddc=6,ttc=14,ep=15,comfort=2).items():cfg[key]=value
    m=DrivoRModel(cfg);state=torch.load(checkpoint['weights']['path'],map_location='cpu',weights_only=False)['state_dict']
    assert all(k.startswith('agent._drivor_model.') for k in state)
    m.load_state_dict({k.removeprefix('agent._drivor_model.'):v for k,v in state.items()},strict=True)
    assert m.scene_embeds.shape[1]==4 and not cfg.full_history_status and m.num_lidar==0
    m=m.cuda().eval().requires_grad_(False)
    return m,cfg,dict(checkpoint=checkpoint['weights'],config=OmegaConf.to_container(cfg,resolve=True),
        model_source=ref(DR/'navsim/agents/drivoR/drivor_model.py'),
        raw_four_views=True,native_generator64=True,no_training_or_calibration=True)

def inputs():return read(B16/'native_nav2_v1/INPUTS.json')
def material(row,size):
    import numpy as np
    from PIL import Image
    images=[]
    for path in row['images']:
        with Image.open(path) as im:x=np.asarray(im.convert('RGB').resize(size),np.float32)/255.
        images.append(((x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)).transpose(2,0,1))
    assert len(images)==4
    return np.stack(images),np.array(row['ego11'],np.float32)

def progress(done,total,phase):
    if os.environ.get('COMPUTE_POOL_RUN_DIR'):
        sys.path.insert(0,'/mnt/workspace/compute-pool')
        from poollib.monitor import progress as emit
        emit(done,total,phase)
