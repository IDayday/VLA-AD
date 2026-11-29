"""Evaluate released ChainFlow on observation-only official v2 exports.

Runs under the model's v1 module tree; the input exporter runs in the official
v2 tree.  No scene labels or metric caches are available to this process.
"""
import argparse
import json
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
from chainflow_online_learning import OnlineChainFlow, torch

def make_inputs(row):
    statuses = [SimpleNamespace(**{k:np.asarray(v) for k,v in status.items()}) for status in row['ego_statuses']]
    assert len(statuses) == 4
    command = np.asarray(statuses[-1].driving_command)
    assert command.shape == (4,) and np.isin(command, [0,1]).all() and command.sum() == 1, 'invalid navigation command'
    loaded, paths = {}, {}
    for name in ['cam_f0','cam_b0','cam_l0','cam_r0']:
        cam = row['cameras'][name]
        path = Path(cam['image_path'])
        with Image.open(path) as im:
            image = np.asarray(im.convert('RGB'))
        assert list(image.shape) == cam['image_shape']
        fields = {k:np.asarray(cam[k]) for k in ['sensor2lidar_rotation','sensor2lidar_translation','intrinsics','distortion']}
        loaded[name] = SimpleNamespace(image=image, **fields)
        paths[name] = SimpleNamespace(image=str(path), **fields)
    for name in ['cam_l1','cam_l2','cam_r1','cam_r2']:
        loaded[name] = paths[name] = SimpleNamespace(image=None)
    empty = SimpleNamespace(**{name:SimpleNamespace(image=None) for name in loaded})
    return (SimpleNamespace(ego_statuses=statuses,cameras=[empty,empty,empty,SimpleNamespace(**loaded)]),
            SimpleNamespace(ego_statuses=statuses,cameras=[empty,empty,empty,SimpleNamespace(**paths)]))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--observations',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--allocator-cap-gib',type=int,default=12)
    parser.add_argument('--shard-index',type=int,default=0)
    parser.add_argument('--shard-count',type=int,default=1)
    parser.add_argument('--exclude-summary',type=Path)
    args=parser.parse_args()
    source=json.loads(args.observations.read_text())
    assert source['schema']=='navhard_observation_only_v1' and source['status']=='passed'
    assert args.shard_count>0 and 0<=args.shard_index<args.shard_count
    rows=source['records'][args.shard_index::args.shard_count]
    if args.exclude_summary:
        previous=json.loads(args.exclude_summary.read_text())
        assert previous['status']=='passed' and previous['source']==str(args.observations.resolve())
        assert previous['model_variant']=='public ChainFlow with UNKNOWN navigation prompt compatibility fix'
        assert previous['optimizer_updates']==0 and previous['uses_test_for_training'] is False
        already={(x['stage'],x['token']) for x in previous['records']}
        assert len(already)==len(previous['records']) and all(Path(x['path']).is_file() for x in previous['records'])
        rows=[row for row in rows if (row['stage'],row['token']) not in already]
    assert rows
    args.output.mkdir(parents=True,exist_ok=False)
    report={'status':'running','source':str(args.observations.resolve()),'uses_test_for_baseline_selection':True,
            'uses_test_for_training':False,'records':[],'errors':[],'optimizer_updates':0,
            'model_variant':'public ChainFlow with UNKNOWN navigation prompt compatibility fix',
            'unknown_command_rule':'pass original fourth one-hot to planner and use UNKNOWN text for VLM',
            'shard_index':args.shard_index,'shard_count':args.shard_count,'expected_records':len(rows)}
    started=time.monotonic()
    try:
        torch.set_num_threads(4); torch.manual_seed(20261125); torch.cuda.manual_seed_all(20261125)
        torch.cuda.set_per_process_memory_fraction(args.allocator_cap_gib*1024**3/torch.cuda.get_device_properties(0).total_memory,0)
        model=OnlineChainFlow().eval()
        assert model.config.proposal_num==64 and model.config.diffusion_num_inference_steps==12
        with torch.inference_mode():
            for row in rows:
                try:
                    pixels,paths=make_inputs(row)
                    obs={'features':model.image_builder.compute_features(pixels),'vlm_input':paths,
                         'row':{'noise_token':row['token']}}
                    pred,_=model(obs)
                    proposals=pred['proposals'].detach().float().cpu().numpy()[0]
                    scores=pred['pdm_score'].detach().float().cpu().numpy()[0]
                    selected=pred['trajectory'].detach().float().cpu().numpy()[0]
                    assert proposals.shape==(64,8,3) and scores.shape==(64,) and selected.shape==(8,3)
                    assert np.isfinite(selected).all() and np.array_equal(selected,proposals[int(scores.argmax())])
                    dest=args.output/(row['stage']+'_'+row['token']+'.npz')
                    np.savez_compressed(dest,trajectory=selected)
                    report['records'].append({'token':row['token'],'stage':row['stage'],'path':str(dest.resolve()),
                                              'unknown_command':bool(row['ego_statuses'][-1]['driving_command'][3])})
                    if len(report['records']) % 100 == 0:
                        report['wall_seconds']=time.monotonic()-started
                        (args.output/'summary.partial.json').write_text(json.dumps(report,indent=2)+'\n')
                        print(json.dumps({'completed':len(report['records']),'total':len(rows),
                                          'wall_seconds':report['wall_seconds']}),flush=True)
                except Exception as exc:
                    report['errors'].append({'token':row['token'],'stage':row['stage'],'error':repr(exc)})
                    break
        report['status']='passed' if not report['errors'] and len(report['records'])==len(rows) else 'failed'
        report['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
        report['peak_reserved_bytes']=torch.cuda.max_memory_reserved()
    except Exception:
        report['status']='failed';report['traceback']=traceback.format_exc()
    report['wall_seconds']=time.monotonic()-started
    (args.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    if report['status']!='passed': raise SystemExit(1)

if __name__=='__main__':main()
