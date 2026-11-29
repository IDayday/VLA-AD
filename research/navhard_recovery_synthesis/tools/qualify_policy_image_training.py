"""Two-update image-to-trajectory gradient qualification on audited TRAIN data.

Existing static-world controls qualify the training interface only. Unqualified
joint-world renders are deliberately not inputs. No efficacy conclusion.
"""
import argparse
import json
import math
import pickle
import time
import traceback
from pathlib import Path

from policy_image_learning import configure_policy_training, image_generator_loss, parameter_role
from train_recovery import ROOT, torch, np, OmegaConf, FPDDriveModel, load_checkpoint
from c1_data_contract import load_input_manifest
from fpd_drive.navsim import _move_features
from navsim.common.dataclasses import AgentInput, SensorConfig
from navsim.agents.drivoR.drivor_features import DrivoRFeatureBuilder


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    report={'status':'running','test_data_used':False,'optimizer_updates':0,'synchronized_optimizer_updates':0,
            'source_manifest':str(args.manifest),'scope':'Two-update gradient engineering qualification, not recovery efficacy or original training reproduction',
            'uses_frozen_visual_feature_cache':False,'records':[]}
    try:
        # This first image-backward measurement is allowed on an occupied card
        # under the user's shared-resource grant. Limit our own Torch allocator
        # before model/input allocation; admission separately reserves >=8GiB
        # beyond this cap for native CUDA/context usage and shared-load changes.
        allocator_cap_bytes=12*1024**3
        total_memory=torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(allocator_cap_bytes/total_memory,device=0)
        report['torch_allocator_cap_bytes']=allocator_cap_bytes
        torch.set_num_threads(4);torch.manual_seed(20261125);torch.cuda.manual_seed_all(20261125)
        manifest=load_input_manifest(args.manifest)
        real=[r for r in manifest['records'] if r['source_kind']=='source_real']
        shifted=sorted([r for r in manifest['records'] if r['source_kind']=='shifted_render'],key=lambda x:x['lateral_offset_m'])
        assert len(real)==1 and shifted
        rows=[real[0],shifted[0]]
        cfg=OmegaConf.load(ROOT/'repos/FPD-Drive/configs/inference/pro_v2.yaml')
        cfg.evaluation.source='research_manifest'
        cfg.model.config.image_backbone.model_weights=str(ROOT/'checkpoints/dinov2/model.safetensors')
        model=FPDDriveModel(cfg);load_checkpoint(model,ROOT/'checkpoints/fpd/pro_v2.pt')
        # FP32 master parameters with BF16 autocast; this is a new adaptation
        # protocol, not an exact match to historical BF16-rounded pilot training.
        model.to(device='cuda',dtype=torch.float32)
        report['parameter_counts']=configure_policy_training(model)
        original={n:v.detach().cpu().clone() for n,v in model.named_parameters()}
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=2e-5,weight_decay=.01)
        builder=DrivoRFeatureBuilder(cfg.model.config)
        sensors=SensorConfig(**{k:list(cfg.model.config[k]) for k in
            ['cam_f0','cam_l0','cam_l1','cam_l2','cam_r0','cam_r1','cam_r2','cam_b0','lidar_pc']})
        for step,row in enumerate(rows,1):
            assert row['research_split']=='train'
            frames=pickle.load(open(row['metadata_path'],'rb'))
            def build(items):
                return builder.compute_features(AgentInput.from_scene_dict_list(items,Path(row['sensor_root']),4,sensors))
            features=build(frames[:4]);poison=build(frames[:4]+[{'forbidden_future':True}]*8)
            assert all(torch.equal(v,poison[k]) for k,v in features.items())
            assert features['image'].shape==(4,3,672,1148)
            features=_move_features({k:v.unsqueeze(0) for k,v in features.items()},torch.device('cuda'),torch.float32)
            features['image'].requires_grad_(True)
            teacher=np.load(row['teacher_path'])['teacher']
            assert teacher.shape==(8,3) and np.isfinite(teacher).all()
            target=torch.tensor(teacher,dtype=torch.float32,device='cuda')[None]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda',dtype=torch.bfloat16):
                loss,terms=image_generator_loss(model,features,target)
            assert torch.isfinite(loss)
            loss.backward()
            def grad_norm(predicate):
                return math.sqrt(sum(float(p.grad.detach().float().square().sum()) for n,p in model.named_parameters()
                                     if predicate(n) and p.grad is not None))
            gradients={g:grad_norm(lambda n:parameter_role(n)==g) for g in
                       ['visual_adapter','ego_encoder','generator','scorer','foundation_frozen']}
            lora=grad_norm(lambda n:'.attn.qkv.linear_' in n)
            assert all(math.isfinite(v) for v in gradients.values())
            assert all(gradients[g]>0 for g in ['visual_adapter','ego_encoder','generator']) and lora>0
            assert all(p.grad is None for n,p in model.named_parameters() if not p.requires_grad)
            pixel=features['image'].grad
            assert pixel is not None and torch.isfinite(pixel).all()
            pixel_norms=pixel.float().square().sum(dim=(2,3,4)).sqrt()[0].tolist()
            assert all(v>0 for v in pixel_norms)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
            optimizer.step()
            report['optimizer_updates']=step
            torch.cuda.synchronize()
            report['synchronized_optimizer_updates']=step
            item={'step':step,'key':row['key'],'loss':float(loss.detach()),
                  'terms':{k:float(v.detach()) for k,v in terms.items()},'gradient_norms':gradients,
                  'visual_LoRA_gradient_norm':lora,'camera_pixel_gradient_norms':pixel_norms,
                  'poisoned_future_features_equal':True}
            report['records'].append(item);print(json.dumps(item),flush=True)
        changes={g:0. for g in report['parameter_counts']}
        for name,param in model.named_parameters():
            d=float((param.detach().cpu()-original[name]).abs().max())
            changes[parameter_role(name)]=max(changes[parameter_role(name)],d)
        assert changes['scorer']==changes['foundation_frozen']==0.
        assert all(changes[g]>0 for g in ['visual_adapter','ego_encoder','generator'])
        checkpoint=args.output/'engineering_checkpoint.pt'
        torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                    'optimizer':optimizer.state_dict(),'steps':2,'scope':report['scope']},checkpoint)
        report.update(status='passed_two_update_image_gradient_qualification',max_parameter_change=changes,
                      checkpoint=str(checkpoint),peak_allocated_bytes=torch.cuda.max_memory_allocated())
    except Exception:
        report.update(status='failed',traceback=traceback.format_exc());raise
    finally:
        report['wall_seconds']=time.monotonic()-start
        (args.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
