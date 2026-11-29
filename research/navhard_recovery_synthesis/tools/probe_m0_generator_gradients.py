"""One-example M0 backward-path probe; no optimizer, updates or test data.

Requires fresh approved GPU admission, an explicit 32 GiB Torch allocator cap,
and source TRAIN data that passed the existing pilot input contract. This is a
preflight, not a training experiment or proof of model improvement.
"""
import argparse
import json
import math
import pickle
import time
import traceback
from pathlib import Path

from smoke_drivevla_m0_navhard import ROOT, REPO, torch, instantiate, OmegaConf
from navsim.common.dataclasses import AgentInput,SensorConfig
from joint_vla_training_data import load_plan
from m0_generator_trajectory_loss import generator_trajectory_loss
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    report=dict(status='running',scope='one TRAIN recovery sample, native M0 forward and trajectory-only backward, no optimizer or update',optimizer_updates=0,test_data_used=False)
    try:
        torch.set_num_threads(4);torch.manual_seed(20261125);torch.cuda.manual_seed_all(20261125)
        cap=32*1024**3;torch.cuda.set_per_process_memory_fraction(cap/torch.cuda.get_device_properties(0).total_memory,0)
        cfg=OmegaConf.load(REPO/'configs/base_model_navtest.yaml');cfg.checkpoint_path='/mnt/project/DriveVLA-M0-modelscope/best-epoch_26-step_174312.server_merged.ckpt';cfg.vlm_config.vlm_path='/mnt/project/DriveVLA-M0-models/InternVL3-2B';cfg.action_head_config.image_backbone.model_weights=str(ROOT/'checkpoints/dinov2/model.safetensors')
        plan_path=ROOT/'operations/g_first_pilot_round1_prepared_20261125/random_synthesis_plan.json';plan,rows=load_plan(plan_path);entry=next(e for e in plan['records'] if e['kind']=='qualified_joint_recovery');row=rows[entry['key']]
        with Path(row['metadata_path']).open('rb') as f:frames=pickle.load(f)
        assert len(frames)==4 and row['test_data_used'] is False
        sensor=SensorConfig.build_no_sensors();sensor.cam_f0=[3];agent_input=AgentInput.from_scene_dict_list(frames,Path(row['sensor_root']),4,sensor,load_image_path=True)
        teacher=np.load(row['teacher_path'])['teacher'];assert teacher.shape==(8,3) and np.isfinite(teacher).all()
        model=instantiate(cfg);model.initialize();model.to('cuda');model.eval()
        for param in model.parameters():param.requires_grad_(False)
        generator_prefixes=('q_former.','hist_encoding.','init_feature.','trajectory_decoder.','traj_head.')
        for name,param in model.action_head.named_parameters():
            if name=='scene_embeds' or name.startswith(generator_prefixes):param.requires_grad_(True)
        enabled=[name for name,param in model.named_parameters() if param.requires_grad];assert enabled
        assert not any(name.startswith(('backbone.','action_head.scorer.','action_head.scorer_attention.','action_head.pos_embed.')) for name in enabled)
        inputs={}
        for builder in model.get_feature_builders(): inputs.update(builder.compute_features(agent_input))
        inputs={k:v.unsqueeze(0) if isinstance(v,torch.Tensor) else v for k,v in inputs.items()}
        pred=model.forward(inputs);target=torch.as_tensor(teacher,dtype=torch.float32,device='cuda').unsqueeze(0)
        loss=generator_trajectory_loss(pred,target,prev_weight=float(cfg.loss.prev_weight),inter_weight=float(cfg.loss.inter_weight),trajectory_weight=float(cfg.loss.trajectory_weight))
        assert torch.isfinite(loss);loss.backward();torch.cuda.synchronize()
        groups={}
        for group,prefix in [('q_former','action_head.q_former.'),('ego_status','action_head.hist_encoding.'),('proposal_embedding','action_head.init_feature.'),('trajectory_decoder','action_head.trajectory_decoder.'),('trajectory_heads','action_head.traj_head.'),('scene_embeddings','action_head.scene_embeds')]:
            values=[q.grad for n,q in model.named_parameters() if n.startswith(prefix) and q.grad is not None]
            finite=all(bool(torch.isfinite(x).all()) for x in values);norm=math.sqrt(sum(float((x.detach().float()**2).sum().item()) for x in values))
            groups[group]=dict(tensors=len(values),finite=finite,l2_norm=norm)
        frozen=[name for name,param in model.named_parameters() if not param.requires_grad and param.grad is not None]
        assert not frozen, f'frozen parameter acquired gradient: {frozen[:5]}'
        assert all(v['tensors']>0 and v['finite'] and v['l2_norm']>0 for v in groups.values()),groups
        report.update(status='passed',source_plan=str(plan_path),sample_key=row['key'],source_session=row['parent_session'],trajectory_loss=float(loss.detach().cpu()),gradient_groups=groups,frozen_parameter_gradient_count=len(frozen),trainable_parameter_count=sum(q.numel() for q in model.parameters() if q.requires_grad),eval_mode=True,backbone_and_scorer_parameters_frozen=True,shared_features_can_change_scorer_outputs=True,torch_allocator_cap_bytes=cap,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except Exception:
        report.update(status='failed',traceback=traceback.format_exc())
    report['wall_seconds']=time.monotonic()-start
    (args.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(report),flush=True)
    if report['status']!='passed':raise SystemExit(1)


if __name__=='__main__':main()
