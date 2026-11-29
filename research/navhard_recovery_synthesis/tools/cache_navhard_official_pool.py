"""Cache official two-stage scenarios with the unmodified v2 processor.

Labels stay in this separate scoring process. Outputs are never consumed by the
model inference process. A JSONL receipt preserves per-token failures.
"""
import argparse
import concurrent.futures
import json
import multiprocessing
import os
import sys
import traceback
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'repos/navsim'))
sys.path.insert(1,str(ROOT/'repos/ChainFlow-VLA/nuplan-devkit'))
from hydra.utils import instantiate
from omegaconf import OmegaConf
from navsim.common.dataloader import SceneLoader
from navsim.common.dataclasses import SensorConfig,Scene
from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

def cache_one(job):
    token, stage, data, out=job
    try:
        if stage=='stage_one':
            scene=Scene.from_scene_dict_list(data,None,num_history_frames=4,num_future_frames=8,
                                            sensor_config=SensorConfig.build_no_sensors())
        else:
            scene=Scene.load_from_disk(Path(data),None,SensorConfig.build_no_sensors())
        assert scene.scene_metadata.initial_token==token
        scenario=NavSimScenario(scene,map_root=os.environ['NUPLAN_MAPS_ROOT'],map_version='nuplan-maps-v1.0')
        processor=MetricCacheProcessor(cache_path=Path(out),force_feature_computation=False,
                         proposal_sampling=TrajectorySampling(num_poses=40,interval_length=0.1))
        entry=processor.compute_and_save_metric_cache(scenario)
        assert entry is not None and Path(entry.file_name).is_file()
        return {'token':token,'stage':stage,'status':'passed','path':str(entry.file_name)}
    except Exception:
        return {'token':token,'stage':stage,'status':'failed','traceback':traceback.format_exc()}

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4,choices=[1,2,4]);p.add_argument('--limit-per-stage',type=int,default=0);a=p.parse_args()
    sf=instantiate(OmegaConf.load(ROOT/'repos/navsim/navsim/planning/script/config/common/train_test_split/scene_filter/navhard_two_stage.yaml'))
    base=Path('/mnt/navsim')
    loader=SceneLoader(data_path=base/'test_navsim_logs/test',original_sensor_path=base/'test_sensor_blobs/test',
        synthetic_sensor_path=base/'navhard_two_stage/sensor_blobs',synthetic_scenes_path=base/'navhard_two_stage/synthetic_scene_pickles',
        scene_filter=sf,sensor_config=SensorConfig.build_no_sensors())
    first=sorted(loader.tokens_stage_one);second=sorted(loader.reactive_tokens_stage_two)
    assert len(first)==450 and len(second)==5462 and not (set(first)&set(second))
    if a.limit_per_stage: first=first[:a.limit_per_stage];second=second[:a.limit_per_stage]
    a.output.mkdir(parents=True,exist_ok=False)
    jobs=[(t,'stage_one',loader.scene_frames_dicts[t],str(a.output)) for t in first]
    jobs += [(t,'stage_two',str(loader.synthetic_scenes[t][0]),str(a.output)) for t in second]
    records=[]
    # The loader initializes native map libraries with helper threads; forking
    # that process can deadlock inherited locks. Start clean interpreter workers.
    with (a.output/'records.jsonl').open('x') as log, concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        iterator=iter(jobs)
        pending={pool.submit(cache_one,job) for job in [next(iterator) for _ in range(min(len(jobs),a.workers*2))]}
        while pending:
            finished,pending=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
            for future in finished:
                rec=future.result();records.append(rec);log.write(json.dumps(rec)+'\n');log.flush()
                if len(records)%100==0:print(json.dumps({'completed':len(records),'failed':sum(r['status']!='passed' for r in records)}),flush=True)
                try: pending.add(pool.submit(cache_one,next(iterator)))
                except StopIteration: pass
    result={'status':'passed' if all(r['status']=='passed' for r in records) and len(records)==len(jobs) else 'completed_with_failures',
      'count':len(records),'failed':sum(r['status']!='passed' for r in records),'stage_one':len(first),'stage_two':len(second),
      'records_path':str((a.output/'records.jsonl').resolve()),'uses_test_for_baseline_selection':True,'uses_test_for_training':False,
      'processor':'official navsim v2 MetricCacheProcessor','devkit_commit':'0a380a9063d7162ec93d0f51e9990ebac585f720'}
    (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    if result['status']!='passed':raise SystemExit(1)

if __name__=='__main__':main()
