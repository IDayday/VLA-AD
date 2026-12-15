"""Construct explicit synthetic training scenes and score whole actions using the pinned NAVSIM v2.2 policy."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
import numpy as np

import clean_bank as bank
import clean_bank_score as native
from clean_bank_api import CleanActionBank
from pack_labels import atomic_json
from simscale_panel import PANEL,ROOT,read_case
from tracking_geometry import activate_runtime
from vlm_prefix import observations


def init():
    global PROCESSOR,CANDIDATES
    runtime=ROOT/'cache/simscale-native-runtime'
    activate_runtime('v2.2',runtime)
    native.initialize('v2.2','TRAIN',bank.ROOT/'BANK.npz')
    from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
    PROCESSOR=MetricCacheProcessor(None,False,bank.score.sampling)
    CANDIDATES=CleanActionBank()


def scene_for(row):
    from navsim.common.dataclasses import Scene,SensorConfig
    from navsim.common.enums import SceneFrameType
    from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
    frames,cameras=read_case(row)
    # No published LiDAR is used. The library nevertheless converts its path to
    # Path() before checking SensorConfig, so use an empty path for a missing sensor.
    no_sensors=[f|{'lidar_path':f['lidar_path'] or ''} for f in frames]
    scene=Scene.from_scene_dict_list(no_sensors,cameras,4,8,SensorConfig.build_no_sensors())
    instance=NavSimScenario(scene,'/mnt/data/navsim/maps','nuplan-maps-v1.0')
    cache=PROCESSOR.compute_metric_cache(instance)
    # Public SimScale uses a '-NNN' suffix. The official cache builder uses a
    # 17-character check for the separate NavHard format. Specify the known source
    # type here so the recorded pseudo-expert is never used as a human penalty filter.
    cache=replace(cache,scene_type=SceneFrameType.SYNTHETIC,human_trajectory=None)
    if cache.log_name!=frames[3]['log_name'] or cache.timepoint.time_us!=int(frames[3]['timestamp']):
        raise ValueError('Synthetic timestamp or log differs from its published history')
    return frames,cache


def smoke(args):
    init()
    rows=json.loads(PANEL.read_bytes())['rows']
    selected=[rows[i] for i in range(min(4,len(rows)))]
    stats=[]
    for row in selected:
        start=time.monotonic()
        frames,cache=scene_for(row)
        aux=observations(frames[:4])[-1]
        ids=CANDIDATES.candidate_ids(aux,row['uid'])
        values=native.vectorized_labels(cache,ids,'v2.2')
        log=frames[3]['log_name']
        tests=[0,18,45]
        for i in tests:
            independent=native.native_labels(cache,ids[i],'v2.2','TRAIN',log,frames[3]['token'])
            np.testing.assert_allclose(independent,values[i],rtol=0,atol=1.e-9)
        if not np.isfinite(values).all() or values.min()<0 or values.max()>1:
            raise ValueError('Nonfinite synthetic training feedback')
        stats.append({'uid':row['uid'],'origin':row['origin'],'teacher':row['teacher'],'round':row['round'],
                    'scene_type':str(cache.scene_type),'remaining_human':cache.human_trajectory is not None,
                    'singletons_verified':len(tests),'menu':len(ids),'wall_s':time.monotonic()-start})
        print(row['teacher'],row['round'],stats[-1]['wall_s'],flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    atomic_json(args.out/'PASS.json',{'status':'PASS','scope':'engineering validation on original TRAIN parents',
                'score_version':'v2.2, frozen replay of the teacher-induced traffic; candidate is actually tracked',
                'examples':stats})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    smoke(p.parse_args())
