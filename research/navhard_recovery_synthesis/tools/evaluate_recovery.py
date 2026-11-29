"""Native FPD inference from frozen causal features; no geometry labels are consumed."""
import argparse
import json
import signal
import time
import traceback
from pathlib import Path

from train_recovery import ROOT, cached_inference, FPDDriveModel, load_checkpoint, OmegaConf, torch

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache-summary',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--split',choices=['train','dev'],default='dev')
    parser.add_argument('--max-records',type=int,default=0)
    args=parser.parse_args()
    source=json.loads(args.cache_summary.read_text());assert source['status']=='passed'
    records=[x for x in source['records'] if x['research_split']==args.split]
    assert len({x['key'] for x in records})==len(records)
    if args.split=='dev' and not args.max_records:
        assert len(records)==180, 'Full DEV evaluation requires all90 normal/recovery pairs'
    if args.max_records:records=records[:args.max_records]
    assert records
    args.output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    summary={'status':'running','checkpoint':str(args.checkpoint),'source_cache':str(args.cache_summary),
             'split':args.split,'records':[],'optimizer_updates':0,'test_data_used':False,
             'coverage_scope':'smoke' if args.max_records else 'full',
             'scope':'native_inference_from_frozen_current_observation_representation'}
    def terminate(signum,frame):raise TimeoutError(f'Inference terminated by signal {signum}')
    signal.signal(signal.SIGTERM,terminate)
    try:
        torch.set_num_threads(4)
        cfg=OmegaConf.load(ROOT/'repos/FPD-Drive/configs/inference/pro_v2.yaml')
        cfg.evaluation.source='research_manifest'
        cfg.model.config.image_backbone.model_weights=str(ROOT/'checkpoints/dinov2/model.safetensors')
        model=FPDDriveModel(cfg);load_checkpoint(model,args.checkpoint)
        model.to(device='cuda',dtype=torch.bfloat16).eval()
        capture={}
        def hook(module,inputs,outputs):capture.update({k:v.detach().cpu() for k,v in outputs[0].items()})
        handle=model.fpd_planner.scorer.register_forward_hook(hook)
        for record in records:
            data=torch.load(record['path'],map_location='cpu',weights_only=False)
            assert data['research_split']==args.split and data['token']==record['token']
            with torch.inference_mode(),torch.amp.autocast('cuda',dtype=torch.bfloat16):
                selected,proposals=cached_inference(model,data['scene_features'].cuda(),data['ego_status'].cuda(),
                                                    [data['token']],[data['stage_id']])
            assert torch.isfinite(selected).all() and torch.isfinite(proposals).all()
            path=args.output/(record['key']+'.pt')
            torch.save({'token':data['token'],'stage_id':data['stage_id'],'source_kind':data['source_kind'],
                        'scene_id':data['scene_id'],'parent_session':data['parent_session'],
                        'research_split':data['research_split'],'selected':selected.cpu(),
                        'proposals':proposals.cpu(),'logits':dict(capture)},path)
            # Input cache timings and parity describe the original checkpoint,
            # not this new inference. Preserve them only as explicit provenance.
            inherited_stats={k:record[k] for k in ['seconds','peak_allocated_bytes','native_selection_equal'] if k in record}
            out={k:v for k,v in record.items() if k not in inherited_stats}
            out.update(path=str(path),original_input_cache_path=record['path'],input_cache_provenance=inherited_stats)
            summary['records'].append(out)
            if len(summary['records'])%20==0:print(json.dumps({'completed':len(summary['records']),'total':len(records)}),flush=True)
        handle.remove();torch.cuda.synchronize();summary['status']='passed'
    except Exception:
        summary.update(status='failed',traceback=traceback.format_exc())
        raise
    finally:
        summary['wall_seconds']=time.monotonic()-start
        (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
        print(json.dumps({k:v for k,v in summary.items() if k!='records'}),flush=True)

if __name__=='__main__':
    main()
