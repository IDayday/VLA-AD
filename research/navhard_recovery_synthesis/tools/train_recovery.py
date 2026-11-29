"""Explicit additional-supervision protocol on the released frozen-vision FPD policy.

This is not a reproduction of the unreleased original FPD training. All arms
share the same released inference initialization, data exposure and optimizer.
"""
import argparse
import json
import math
import os
import random
import signal
import sys
import time
import traceback
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'repos/DrivoR'))
sys.path.insert(0,str(ROOT/'repos/FPD-Drive'))
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from fpd_drive.model import FPDDriveModel, load_checkpoint, _stack_scenario_noise

GENERATOR_PREFIXES=('fpd_planner.init_feature.','fpd_planner.trajectory_decoder.',
                    'fpd_planner.traj_head.','refiner.')
SCORER_PREFIXES=('fpd_planner.pos_embed.','fpd_planner.scorer_attention.','fpd_planner.scorer.')
HEADS=['no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound',
       'ego_progress','driving_direction_compliance','comfort']
EXPECTED_LABELS=HEADS[:-1]+['history_comfort']

def cached_inference(model,scene,ego,tokens,stages):
    features={'ego_status':ego}
    base=model.fpd_planner(features,scene_features=scene)['proposals']
    noise=_stack_scenario_noise(base,tokens,27)
    refined=model.refiner.sample(base,scene,ego[:,-1,3:].to(base.dtype),initial_residual=noise)
    selected=model._score_proposals(features,scene,torch.cat([refined],dim=1),stages)
    return selected,refined

def group(name):
    if name.startswith(GENERATOR_PREFIXES):return 'G'
    if name.startswith(SCORER_PREFIXES):return 'S'
    return 'shared_frozen'

def losses(model,batch,arm):
    scene,ego,target=batch['scene_features'],batch['ego_status'],batch['teacher']
    terms={}
    if 'G' in arm:
        base=model.fpd_planner({'ego_status':ego},scene_features=scene)['proposals']
        distance=(base.detach().float()[...,:2]-target[:,None,:,:2]).norm(dim=-1).mean(dim=-1)
        winner=distance.argmin(dim=1)
        chosen=base[torch.arange(base.shape[0],device=base.device),winner].float()
        terms['proposal_l1']=(chosen-target).abs().sum(dim=-1).mean()
        residual=target-chosen.detach()
        timesteps=torch.randint(model.refiner.ddim_num_train_timesteps,(len(target),),device=target.device)
        alpha=model.refiner.ddim_alphas_cumprod[timesteps].float()[:,None,None]
        noise=torch.randn_like(residual)
        noisy=alpha.sqrt()*residual+(1-alpha).sqrt()*noise
        predicted=model.refiner.velocity(noisy[:,None],scene,ego[:,-1,3:],timesteps)[:,0].float()
        terms['noise_mse']=(predicted-noise).square().sum(dim=-1).mean()
        reconstructed=chosen.detach()+(noisy-(1-alpha).sqrt()*predicted)/alpha.sqrt().clamp_min(1e-12)
        terms['reconstruction_l1']=(reconstructed-target).abs().sum(dim=-1).mean()
    if 'S' in arm:
        proposals=batch['proposals']
        ego_token=model.fpd_planner.hist_encoding(ego[:,-1])[:,None]
        embedded=model.fpd_planner.pos_embed(proposals.flatten(-2).detach())
        tokens=model.fpd_planner.scorer_attention(embedded,scene)+ego_token
        logits=model.fpd_planner.scorer(proposals,tokens)[0]
        terms['metric_bce']=sum(F.binary_cross_entropy_with_logits(logits[h].float(),batch['labels'][...,i])
                                for i,h in enumerate(HEADS))
    # Every term has coefficient one, fixed across arms. No model-score labels,
    # future-image teacher, online reward, or hidden safety correction is added.
    return sum(terms.values()),terms

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--labels-summary',type=Path,required=True)
    parser.add_argument('--source',choices=['nominal','recovery'],required=True)
    parser.add_argument('--arm',choices=['G','S','GS'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--steps',type=int,required=True)
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--seed',type=int,default=20261124)
    parser.add_argument('--lr',type=float,default=2e-5)
    parser.add_argument('--weight-decay',type=float,default=0.01)
    parser.add_argument('--warmup-steps',type=int,default=50)
    parser.add_argument('--pair-list',type=Path)
    parser.add_argument('--resume',type=Path)
    args=parser.parse_args()
    assert args.steps>0 and args.batch_size>0 and args.lr>0 and args.warmup_steps>=0
    args.output.mkdir(parents=True,exist_ok=False)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    (args.output/'training_config.json').write_text(json.dumps(config,indent=2))
    start=time.monotonic();stop_requested=False;completed=0
    report={'status':'running','config':config,'optimizer_updates':0,'test_data_used':False,
            'protocol':'additional_supervision_frozen_visual_and_ego_representation',
            'loss_coefficients':{'proposal_l1':1,'noise_mse':1,'reconstruction_l1':1,'metric_bce':1},
            'scorer_scope':'Six native heads; no traffic-light or lane-keeping prediction head',
            'comfort_target':'NAVSIM_v2_history_comfort','failures':[]}
    def terminate(signum,frame):
        nonlocal stop_requested
        stop_requested=True  # finish the optimizer boundary before saving
    signal.signal(signal.SIGTERM,terminate)
    try:
        torch.set_num_threads(4)
        random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
        labels=json.loads(args.labels_summary.read_text());assert labels['status']=='passed' and not labels['failures']
        if args.steps>3:
            assert labels['coverage_scope']=='full' and labels['complete_cohort'] and labels['requested_records']==978
        else:
            assert labels['coverage_scope'] in ['smoke','full']
        allowed=set(labels['qualified_train_pair_ids'])
        if args.pair_list:
            selected=set(json.loads(args.pair_list.read_text()))
            assert selected and selected<=allowed
            allowed=selected
        records=sorted([x for x in labels['records'] if x['scene_id'] in allowed and
                        x['research_split']=='train' and x['source_kind']==args.source],key=lambda x:x['scene_id'])
        assert len(records)==len(allowed)>0
        assert all(x['research_split']=='train' and x['teacher_passes_raw_safety'] for x in records)
        arrays={k:[] for k in ['scene_features','ego_status','proposals','teacher','labels']}
        for record in records:
            data=torch.load(record['path'],map_location='cpu',weights_only=False)
            assert data['token']==record['token'] and data['research_split']=='train'
            target=np.load(record['label_path'])
            assert list(target['head_metrics'])==EXPECTED_LABELS
            for key in ['scene_features','ego_status','proposals']:
                arrays[key].append(data[key][0].float())
            arrays['teacher'].append(torch.tensor(target['teacher'],dtype=torch.float32))
            arrays['labels'].append(torch.tensor(target['labels'],dtype=torch.float32))
        arrays={k:torch.stack(v).to('cuda') for k,v in arrays.items()}
        assert all(torch.isfinite(x).all() for x in arrays.values())
        report.update(training_pairs=len(records),training_sessions=len({x['parent_session'] for x in records}),
                      pair_ids=[x['scene_id'] for x in records],parameter_updates_expected=args.arm)
        cfg=OmegaConf.load(ROOT/'repos/FPD-Drive/configs/inference/pro_v2.yaml')
        cfg.evaluation.source='research_manifest'
        cfg.model.config.image_backbone.model_weights=str(ROOT/'checkpoints/dinov2/model.safetensors')
        model=FPDDriveModel(cfg);load_checkpoint(model,ROOT/'checkpoints/fpd/pro_v2.pt')
        diffusion_schedule=model.refiner.ddim_alphas_cumprod.detach().clone()
        model.to(device='cuda',dtype=torch.bfloat16).eval()
        first=torch.load(records[0]['path'],map_location='cpu',weights_only=False)
        with torch.inference_mode(),torch.amp.autocast('cuda',dtype=torch.bfloat16):
            before,refined=cached_inference(model,first['scene_features'].cuda(),first['ego_status'].cuda(),
                                            [first['token']],[first['stage_id']])
        assert torch.equal(before.cpu(),first['selected']), 'Cached native initialization mismatch'
        assert torch.equal(refined.cpu(),first['proposals']), 'Cached native candidates mismatch'
        report['native_initialization_parity']=True
        # Use FP32 optimizer parameters initialized from the exact BF16 inference
        # policy in every arm; evaluation always restores the native BF16 path.
        model.float()
        # Keep the analytic training noise schedule at full precision. Native
        # evaluation casts this same configured schedule to BF16 as released.
        model.refiner.ddim_alphas_cumprod.copy_(diffusion_schedule.cuda())
        for name,param in model.named_parameters():param.requires_grad_(group(name) in args.arm)
        trainable=[p for p in model.parameters() if p.requires_grad]
        assert trainable
        originals={n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
        report['trainable_parameters']={g:sum(p.numel() for n,p in model.named_parameters() if p.requires_grad and group(n)==g) for g in ['G','S']}
        optimizer=torch.optim.AdamW(trainable,lr=args.lr,weight_decay=args.weight_decay)
        sampler=torch.Generator(device='cpu').manual_seed(args.seed)
        if args.resume:
            state=torch.load(args.resume,map_location='cpu',weights_only=False)
            for key in ['source','arm','steps','batch_size','seed','lr','weight_decay','warmup_steps','labels_summary','pair_list']:
                assert state['training_config'][key]==config[key],key
            assert state['pair_ids']==report['pair_ids']
            model.load_state_dict(state['state_dict'],strict=True);optimizer.load_state_dict(state['optimizer'])
            completed=int(state['completed_steps']);sampler.set_state(state['sampler_state'])
            torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
            np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
        model.train();model.fpd_planner.image_backbone.eval();model.fpd_planner.hist_encoding.eval()
        peak_grad={g:0.0 for g in ['G','S']};last_terms={}
        with (args.output/'steps.jsonl').open('w') as log:
            for step in range(completed,args.steps):
                if stop_requested:break
                indices=torch.randint(len(records),(args.batch_size,),generator=sampler).to('cuda')
                batch={k:v[indices] for k,v in arrays.items()}
                warm=min(1.0,(step+1)/max(1,args.warmup_steps))
                decay=0.5*(1+math.cos(math.pi*max(0,step-args.warmup_steps)/max(1,args.steps-args.warmup_steps)))
                lr=args.lr*warm*max(0.05,decay)
                for parameter_group in optimizer.param_groups:parameter_group['lr']=lr
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda',dtype=torch.bfloat16):loss,terms=losses(model,batch,args.arm)
                assert torch.isfinite(loss), 'Nonfinite loss'
                loss.backward()
                grad_norm={g:math.sqrt(sum(float(p.grad.detach().float().square().sum()) for n,p in model.named_parameters()
                                          if group(n)==g and p.grad is not None)) for g in ['G','S']}
                assert all(p.grad is None for n,p in model.named_parameters() if not p.requires_grad)
                total_norm=float(torch.nn.utils.clip_grad_norm_(trainable,1.0,error_if_nonfinite=True))
                optimizer.step();completed=step+1
                last_terms={k:float(v.detach()) for k,v in terms.items()}
                for g in peak_grad:peak_grad[g]=max(peak_grad[g],grad_norm[g])
                row={'step':completed,'loss':float(loss.detach()),'terms':last_terms,'lr':lr,
                     'gradient_norm_before_clip':total_norm,'gradient_norm_by_group':grad_norm,
                     'elapsed_seconds':time.monotonic()-start}
                log.write(json.dumps(row)+'\n');log.flush()
                if completed<=3 or completed%50==0:print(json.dumps(row),flush=True)
        torch.cuda.synchronize()
        deltas={g:max([float((p.detach().cpu()-originals[n]).abs().max()) for n,p in model.named_parameters()
                       if p.requires_grad and group(n)==g] or [0.0]) for g in ['G','S']}
        if completed and not args.resume:
            assert all(peak_grad[g]>0 and deltas[g]>0 for g in args.arm), (peak_grad,deltas)
        state={'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
               'optimizer':optimizer.state_dict(),'completed_steps':completed,'training_config':config,
               'pair_ids':report['pair_ids'],'sampler_state':sampler.get_state(),'torch_rng':torch.get_rng_state(),
               'cuda_rng':torch.cuda.get_rng_state_all(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate()}
        temporary=args.output/'checkpoint.tmp';torch.save(state,temporary);temporary.rename(args.output/'checkpoint.pt')
        report.update(status='passed' if completed==args.steps else 'stopped_at_boundary',optimizer_updates=completed,
                      peak_gradient_norm_by_group=peak_grad,max_parameter_change_by_group=deltas,
                      last_loss_terms=last_terms,checkpoint=str(args.output/'checkpoint.pt'),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated())
    except Exception:
        report.update(status='failed',optimizer_updates=completed,traceback=traceback.format_exc())
        raise
    finally:
        report['wall_seconds']=time.monotonic()-start
        (args.output/'summary.json').write_text(json.dumps(report,indent=2))
        print(json.dumps({k:v for k,v in report.items() if k!='pair_ids'}),flush=True)

if __name__=='__main__':
    main()
