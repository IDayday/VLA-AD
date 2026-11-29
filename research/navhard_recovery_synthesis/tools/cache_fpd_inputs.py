"""Cache frozen current-observation representation and native FPD candidates on TRAIN."""
import argparse
import json
import os
import pickle
import signal
import socket
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'repos/DrivoR'))
sys.path.insert(0, str(ROOT / 'repos/FPD-Drive'))
import torch
from omegaconf import OmegaConf
from fpd_drive.model import FPDDriveModel, load_checkpoint
from fpd_drive.navsim import _move_features
from fpd_drive.selection import select_adaptive_top8
from navsim.common.dataclasses import AgentInput, SensorConfig
from navsim.agents.drivoR.drivor_features import DrivoRFeatureBuilder

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-scenes', type=int, required=True)
    args = parser.parse_args()
    assert args.max_scenes > 0
    manifest = json.loads(args.manifest.read_text())
    assert manifest['status'] == 'inputs_qualified_geometry_pending'
    rows = [r for r in manifest['rows'] if r['nominal_current_cameras_available']][:args.max_scenes]
    assert rows and all(r['source_split'] == 'navtrain' for r in rows)
    train_sessions = {r['parent_session'] for r in rows if r['research_split'] == 'train'}
    dev_sessions = {r['parent_session'] for r in rows if r['research_split'] == 'dev'}
    assert not train_sessions & dev_sessions
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    summary = {'status':'running', 'hostname':socket.gethostname(), 'visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
               'source_manifest':str(args.manifest), 'optimizer_updates':0, 'test_data_used':False,
               'scope':'frozen_representation_and_native_outputs_no_metric_labels', 'records':[]}
    def terminate(signum, frame):
        raise TimeoutError(f'Cache terminated by signal {signum}')
    signal.signal(signal.SIGTERM, terminate)
    try:
        torch.set_num_threads(4)
        torch.manual_seed(0)
        device, dtype = torch.device('cuda'), torch.bfloat16
        cfg = OmegaConf.load(ROOT/'repos/FPD-Drive/configs/inference/pro_v2.yaml')
        cfg.evaluation.source = 'research_manifest'
        cfg.evaluation.batch_size = 1
        cfg.evaluation.device = 'cuda'
        cfg.evaluation.dtype = 'bf16'
        cfg.evaluation.checkpoint_path = str(ROOT/'checkpoints/fpd/pro_v2.pt')
        cfg.model.config.image_backbone.model_weights = str(ROOT/'checkpoints/dinov2/model.safetensors')
        OmegaConf.save(cfg,args.output/'effective_config.yaml')
        model = FPDDriveModel(cfg)
        load_checkpoint(model,cfg.evaluation.checkpoint_path)
        model.to(device=device,dtype=dtype).eval()
        model.stages = {}
        builder = DrivoRFeatureBuilder(cfg.model.config)
        sensors = SensorConfig(**{k:list(cfg.model.config[k]) for k in
            ['cam_f0','cam_l0','cam_l1','cam_l2','cam_r0','cam_r1','cam_r2','cam_b0','lidar_pc']})
        capture = {}
        def scene_hook(module, inputs, kwargs):
            capture['scene_features'] = kwargs['scene_features'].detach().clone()
        def proposals_hook(module, inputs, outputs):
            capture['base_proposals'] = outputs['proposals'].detach().clone()
        def score_hook(module, inputs, outputs):
            capture['proposals'] = inputs[0].detach().clone()
            capture['logits'] = {k:v.detach().clone() for k,v in outputs[0].items()}
        handles = [model.fpd_planner.register_forward_pre_hook(scene_hook,with_kwargs=True),
                   model.fpd_planner.register_forward_hook(proposals_hook),
                   model.fpd_planner.scorer.register_forward_hook(score_hook)]
        checked = set()
        for row in rows:
            for kind in ['nominal','recovery']:
                t = time.monotonic()
                if kind == 'recovery':
                    frames = pickle.load(open(row['metadata_path'],'rb'))
                    sensor_root = Path(row['sensor_root'])
                    token, stage = row['token'], 1
                else:
                    full = pickle.load(open(row['nominal_log_path'],'rb'))
                    i = row['nominal_current_index']
                    frames = full[i-3:i+9]
                    sensor_root = Path(row['nominal_sensor_root'])
                    token, stage = row['nominal_token'], 0
                assert len(frames) == 12 and frames[3]['token'] == token
                features = builder.compute_features(AgentInput.from_scene_dict_list(frames[:4],sensor_root,4,sensors))
                if kind not in checked:
                    full_features = builder.compute_features(AgentInput.from_scene_dict_list(frames,sensor_root,4,sensors))
                    assert all(torch.equal(features[k],full_features[k]) for k in features), 'Future exclusion failed'
                    checked.add(kind)
                assert all(torch.isfinite(v).all() for v in features.values())
                assert features['image'].shape == (4,3,672,1148)
                batch = _move_features({k:v.unsqueeze(0) for k,v in features.items()},device,dtype)
                model.stages[token] = stage
                torch.cuda.reset_peak_memory_stats()
                with torch.inference_mode(),torch.amp.autocast('cuda',dtype=dtype):
                    selected = model(batch,[token])
                    replay = select_adaptive_top8(capture['logits'],capture['proposals'],[stage],cfg.evaluation.stage_ranking_weights)
                torch.cuda.synchronize()
                assert torch.equal(selected,replay)
                assert capture['scene_features'].shape == (1,64,256)
                assert capture['proposals'].shape == capture['base_proposals'].shape == (1,64,8,3)
                tensors = {k:v.cpu() for k,v in capture.items() if k!='logits'}
                tensors.update(ego_status=batch['ego_status'].cpu(),selected=selected.cpu(),
                               logits={k:v.cpu() for k,v in capture['logits'].items()})
                assert all(torch.isfinite(v).all() for v in tensors.values() if isinstance(v,torch.Tensor))
                assert all(torch.isfinite(v).all() for v in tensors['logits'].values())
                key = row['scene_id']+'_'+kind
                path = args.output/(key+'.pt')
                torch.save(dict(tensors,token=token,stage_id=stage,source_kind=kind,
                                scene_id=row['scene_id'],parent_session=row['parent_session'],
                                research_split=row['research_split']),path)
                record={'key':key,'path':str(path),'token':token,'stage_id':stage,'source_kind':kind,
                        'scene_id':row['scene_id'],'parent_session':row['parent_session'],
                        'research_split':row['research_split'],'seconds':time.monotonic()-t,
                        'native_selection_equal':True,'peak_allocated_bytes':torch.cuda.max_memory_allocated()}
                summary['records'].append(record)
                if len(summary['records'])%20==0 or len(summary['records'])<=4:
                    print(json.dumps(record),flush=True)
        for handle in handles:
            handle.remove()
        summary.update(status='passed',future_exclusion_checked_for=sorted(checked))
    except Exception:
        summary.update(status='failed',traceback=traceback.format_exc())
        raise
    finally:
        summary['wall_seconds']=time.monotonic()-start
        (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
        print(json.dumps({k:v for k,v in summary.items() if k!='records'}),flush=True)

if __name__ == '__main__':
    main()
