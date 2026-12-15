"""Fresh current-IL raw encoding; no RL post-projector or cached policy labels."""
from pathlib import Path
import hashlib,io,json,os,sys
ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent;W=B16.parent
sys.path.insert(0,str(B16/'frozen/train_v1'))
from b13_common import environment,read,ref,seed

class CurrentILRawEncoder:
    def __init__(self):
        environment('new_controls_current_IL_raw')
        import torch
        from transformers import AutoModel
        il=read(W/'1102-navsim_v2_epdms_evaluation/il_baseline/resources/MODEL.json')
        cfg=read(W/'1016-rl_representation_analysis/configs/repair_final_baseline.json')
        assert Path(il['VLM']).resolve()==Path(cfg['vlm']).resolve()
        original=AutoModel.from_pretrained
        def eager(*args,**kwargs):kwargs['use_flash_attn']=False;return original(*args,**kwargs)
        AutoModel.from_pretrained=eager
        try:
            from model.recogdrive_backbone import RecogDriveBackbone
            self.backbone=RecogDriveBackbone('internvl',il['VLM'],'cuda').eval().requires_grad_(False)
        finally:AutoModel.from_pretrained=original
        from b13_il_library import head
        self.head=head().requires_grad_(False)
        torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        self.original_lm_head=self.backbone.model.language_model.lm_head.forward
        self.backbone.model.language_model.lm_head.forward=lambda x:x
        self.IL_source=il;self.native_head_source=read(B16/'resources/PHYSICAL_INPUTS.json')['native_head_source']

    def verify_released_head(self):
        import torch
        source=self.IL_source['checkpoint'];assert ref(source['path'])=={k:source[k] for k in ['path','sha256']}
        ckpt=torch.load(source['path'],map_location='cpu',weights_only=False)['state_dict']
        state={k.removeprefix('agent.action_head.'):v for k,v in ckpt.items() if k.startswith('agent.action_head.')}
        actual=self.head.state_dict();assert set(state)==set(actual)
        for key,value in state.items():assert torch.equal(value.float(),actual[key].detach().cpu().float()),key
        return dict(released_IL_checkpoint=source,all_action_head_tensors_exact=True,tensors=len(state),
            own_IL_projector_included=True,VLM_source=self.IL_source['VLM'])

    def encode(self,row,strict=False):
        import torch,numpy as np
        from navsim.common.dataclasses import AgentInput,SensorConfig
        from model.recogdrive_features import ReCogDriveFeatureBuilder
        from vlm_core import prepare,question
        from b10_driver_teacher import sample_chain
        from synthetic_pickle_compat_v1 import load_frames
        frames=load_frames(row.get('raw_path',row.get('output_pkl')))
        frames=[dict(f,lidar_path=f.get('lidar_path') or '') for f in frames]
        sensors=SensorConfig(cam_f0=[3],cam_l0=[],cam_l1=[],cam_l2=[],cam_r0=[],cam_r1=[],cam_r2=[],cam_b0=[],lidar_pc=[])
        sensor=Path(row.get('sensor_root','/mnt/data/navsim/generator_sensor_blobs'))
        inp=AgentInput.from_scene_dict_list(frames[:4],sensor,4,sensors)
        raw=ReCogDriveFeatureBuilder(cache_hidden_state=False).compute_features(inp)
        inputs,_=prepare(self.backbone,raw);token=frames[3]['token']
        with torch.inference_mode():
            hidden=self.backbone.model(**inputs).hidden_states[-1].float();z=self.head.feature_encoder(hidden)
        aux=torch.cat([raw[k].reshape(-1) for k in ['history_trajectory','status_feature','high_command_one_hot']]).float().cuda()[None]
        mask=inputs['attention_mask'][0].bool();assert z.shape==(1,2800,384) and aux.shape==(1,24)
        with torch.no_grad():states,plan=sample_chain(self.head,z,aux,token,noise=0)
        assert torch.isfinite(z).all() and torch.isfinite(aux).all() and torch.isfinite(plan).all()
        check=None
        if strict:
            self.backbone.model.language_model.lm_head.forward=self.original_lm_head
            try:
                with torch.inference_mode():original_hidden=self.backbone(raw['pixel_values'].cuda(),[question(raw)],[len(raw['pixel_values'])]).hidden_states[-1].float()
            finally:self.backbone.model.language_model.lm_head.forward=lambda x:x
            h_error=float((original_hidden-hidden).abs().max());assert h_error==0.
            from transformers.feature_extraction_utils import BatchFeature
            torch.manual_seed(seed(token));torch.cuda.manual_seed_all(seed(token))
            with torch.no_grad():native=self.head.get_action(hidden,BatchFeature(data=dict(his_traj=aux[:,:12],status_feature=aux[:,12:20])),deterministic=False)['pred_traj']
            trajectory_error=float(abs(native.reshape(8,3)-plan).max());assert trajectory_error<2e-4
            check=dict(official_raw_VLM_hidden_error=h_error,original_get_action_trajectory_error=trajectory_error,
                own_IL_head_not_RL=True,all_current_front_and_aux_conditions_used=True)
        return dict(z=z[0].cpu().numpy(),mask=mask.cpu().numpy(),aux=aux[0].cpu().numpy(),
            Base_S0=plan.cpu().numpy(),token=token),dict(check=check,native_head_source=self.native_head_source,
            raw_source=ref(row.get('raw_path',row.get('output_pkl'))),VLM=self.IL_source['VLM'])
